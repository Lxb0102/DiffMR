import os
import torch
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import pandas as pd
import torch.nn as nn
from torch.optim import Adam
import torch.nn.functional as F
from torch.utils.data.dataloader import DataLoader
from data_loader import mimic_data, pad_batch_v2_train, pad_batch_v2_eval, pad_num_replace
import numpy as np
from util import llprint
import dill

from outer_models import ddi_rate_score
from outer_models import multi_label_metric
import logging
from model_net import DiffMR

torch.manual_seed(1203)
# torch.manual_seed(42)
import random
from copy import deepcopy

def main(temp_number=None):
    device = "cuda"

    # load data
    voc = dill.load(open(r'..\data\voc_final.pkl', 'rb'))
    data = dill.load(open(r'..\data\records_final.pkl', 'rb'))
    data = [x for x in data if len(x) >= 2]  ### Only admissions more than twice as input ####
    diag_voc, pro_voc, med_voc = voc['diag_voc'], voc['pro_voc'], voc['med_voc']
    voc_size = (len(diag_voc.idx2word) + 1, len(pro_voc.idx2word) + 1, len(med_voc.idx2word) + 1)
    os.makedirs("logs", exist_ok=True)
    log_file = 'logs/epoch_metrics.csv'
    if os.path.exists(log_file):
        os.remove(log_file)
    for patient in range(len(data)):
        for vst in range(len(data[patient])):
            # print(data[patient][vst][0])
            data[patient][vst][0]=[i+1 for i in data[patient][vst][0]]
            data[patient][vst][1]=[i+1 for i in data[patient][vst][1]]
            data[patient][vst][2]=[i+1 for i in data[patient][vst][2]]
    # data split
    split_point = int(len(data) * 2 / 3)
    data_train = data[:split_point]
    eval_len = int(len(data[split_point:]) / 2)
    data_test = data[split_point:split_point + eval_len]
    data_eval = data[split_point + eval_len:]
    ddi_matrix = dill.load(open(r'..\data\ddi_A_final.pkl','rb'))
    #=========================================
    ehr_matrix = dill.load(open('..\data\ehr_adj_final.pkl','rb'))
    ddi_matrix = torch.tensor(ddi_matrix,device=device)
    ddi_matrix = torch.concat([torch.zeros_like(ddi_matrix[0]).unsqueeze(dim=-1),ddi_matrix],dim=-1)
    ddi_matrix = torch.concat([torch.zeros_like(ddi_matrix[0]).unsqueeze(dim=0),ddi_matrix],dim=0)

    print(voc_size)


    train_loader = DataLoader(data_train, batch_size=1, collate_fn=pad_batch_v2_train, shuffle=True, pin_memory=False)
    eval_loader = DataLoader(data_eval, batch_size=1, collate_fn=pad_batch_v2_eval, shuffle=True, pin_memory=False)
    model = DiffMR(emb_dim=64, voc_size=voc_size, device=device, ddi_graph = ddi_matrix,).to(device)
    # print('parameters', get_n_params(model))
    print(torch.cuda.memory_allocated())
    optimizer = Adam(model.parameters(), lr=0.0001)


    # start train

    EPOCH = 50
    demo_loss_1 = nn.BCELoss()
    epoch_log = {
        'epoch': [],
        'train_loss': [],
        'val_f1': [],
        'val_jaccard': [],
        'val_prauc': [],
        'val_ddi_rate': [],
        'val_precision': [],
        'val_recall': [],
        'avg_med_count': []
    }

    for epoch in range(EPOCH):
        ddi_rate = 0
        avg_precise = 0
        avg_recall = 0
        avg_f1 = 0
        count = 1e-6
        model.to(device)
        model.train()
        model_train = True
        all_his = True
        epoch_loss_list = []
        if model_train:
            for index,datas in enumerate(train_loader):
                # [diag,proc,drug,age,gender]
                datas = [i.to(device) for i in datas]
                output,denoise_decoder_out,patient_rep=model(datas,eval_mode=False)
                output = list(output)
                de_output=list(denoise_decoder_out)
                # output = model(datas)[0]

                gt_container = torch.zeros_like(output[0], device=device).reshape(-1,voc_size[2])
                loss3_target = np.full((output[0].size()), -1).reshape([-1,voc_size[2]])
                loss3_target_de = np.full((output[0].size()), -1).reshape([-1, voc_size[2]])

                temp_drug_label = []
                if all_his:
                    for batch_idx, batch in enumerate(temp_drug_label):
                        for idx, seq in enumerate(batch.reshape(-1,batch.size()[-1])):
                            for seq_idx,item in enumerate(seq):
                                try:
                                    loss3_target[batch_idx][seq_idx] = item
                                except:
                                    print(temp_drug_label.size())
                                    loss3_target[batch_idx][seq_idx] = item
                else:
                    for batch_idx, batch in enumerate(temp_drug_label):
                        for idx, seq in enumerate(batch.reshape(-1,batch.size()[-1])):
                            for seq_idx,item in enumerate(seq):
                                try:
                                    # print(temp_drug_label.size())
                                    loss3_target[batch_idx][seq_idx] = item
                                except:
                                    print(temp_drug_label.size())
                                    loss3_target[batch_idx][seq_idx] = item


                loss3_target = loss3_target.reshape(output[0].size())
                if all_his:
                    for batch_idx, batch in enumerate(datas[2][0]):
                        for idx, seq in enumerate(batch):
                            gt_container[batch_idx][seq] = 1.0
                else:
                    gt_container[0][datas[2][0][-1]] = 1


                gt_container = gt_container.reshape(output[0].size())
                if all_his:
                    gt_container[:,0] = 0
                else:
                    gt_container[0] = 0

                loss_1 = demo_loss_1(output[0],gt_container)
                loss_2 = F.multilabel_margin_loss(output[0], torch.LongTensor(loss3_target).to(device))
                loss_fe = loss_1 + 0.02*loss_2
                loss_11 = demo_loss_1(de_output[0], gt_container)
                loss_22 = F.multilabel_margin_loss(de_output[0], torch.LongTensor(loss3_target).to(device))
                loss_de = loss_11 + 0.02 * loss_22  # + co*loss_5 + co*loss_6 + co*loss_7
                loss = 0.2 * loss_de + 0.8 *loss_fe
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                epoch_loss_list.append(loss.item())
                llprint('\r|'+\
                         '#'*int(50*(index/len(train_loader)))+\
                         '-'*int(50-50*(index/len(train_loader)))+\
                         '|{:.2f}%|train_step:{}/{}'.format(100*(index/len(train_loader)),index,len(train_loader))
                        )
        avg_train_loss = np.mean(epoch_loss_list)
        best_f1 = 0
        best_epoch = 0
        best_model_state = None
        save_dir = '..\DiffMR\state_dict\\best_model'
        print()
        model.eval()

        prob_container = []
        gt_container = []
        labels_container = []
        ddi_cnt = 0
        ddi_all_cnt = 0
        avg_med = 0
        for index, datas in enumerate(eval_loader):
            datas = [i.to(device) for i in datas]
            with torch.no_grad():
                # ✅ 显式启用推理模式 eval_mode=True
                output = model(datas, eval_mode=True)
                raw_output, denoise_output, denoise_pat_output, drug_rep = output[0][0], output[0][2], output[2], output[0][2]


                gt_data = datas[2][0]

                for idx, vst in enumerate(raw_output.reshape(-1, voc_size[2])):
                    gt_temp = torch.zeros_like(vst, device=device)

                    if all_his:
                        gt_temp[gt_data[idx]] = 1
                    else:
                        gt_temp[gt_data[-1]] = 1
                    gt_temp[0] = 0
                    avg_med += vst.sum()
                    out_labels = torch.where(vst > 0.35, 1.0, 0.0)
                    ddi_temp_container = out_labels * out_labels.T.unsqueeze(dim=-1)
                    labels_container.append(out_labels)
                    prob_container.append(vst)
                    gt_container.append(gt_temp)

                    if gt_temp.sum() != 0:
                        precise = (out_labels * gt_temp).sum() / (out_labels.sum() + 1e-9)
                        recall = (out_labels * gt_temp).sum() / (gt_temp.sum() + 1e-9)
                    else:
                        continue
                    avg_precise += precise
                    avg_recall += recall

                    if (precise + recall) != 0:
                        f1 = (2.0 * precise * recall) / (precise + recall)
                        avg_f1 += f1

                    ddi_cnt += ddi_rate_score(ddi_temp_container, ddi_matrix)[0]
                    ddi_all_cnt += ddi_rate_score(ddi_temp_container, ddi_matrix)[1]

                    count += 1

                llprint('\r|' +
                        '@' * int(50 * (index / len(eval_loader))) +
                        '-' * int(50 - 50 * (index / len(eval_loader))) +
                        '|{:.2f}%|eval_step:{}/{}'.format(100 * (index / len(eval_loader)), index, len(eval_loader))
                        )
        avg_precise = avg_precise / count
        avg_recall = avg_recall / count
        avg_f1 = avg_f1 / count

        current_model_path = os.path.join(save_dir, f'model_epoch_{epoch + 1}_F1_{avg_f1:.4f}.pt')
        torch.save(model.state_dict(), current_model_path)
        print(f"\n💾 Saved model for epoch {epoch + 1} to {current_model_path}")
        jac, prauc, F_1 = multi_label_metric(gt_container, labels_container, prob_container, voc_size=voc_size)
        try:
            ddi_rate = ddi_cnt / ddi_all_cnt
        except:
            print('没有药物相互作用对')
            ddi_rate = 0

        print('\navg_prc = {}\n'.format(avg_precise),
              'avg_rec = {}\n'.format(avg_recall),
              'jac = {}\n'.format(jac),
              'prauc = {}\n'.format(prauc),
              'avg_f1 = {}\n'.format(avg_f1),
              'ddi_rate = {}\n'.format(ddi_rate),
              'avg_med = {}\n'.format(avg_med / count),
              f"Total allocated GPU memory: {torch.cuda.memory_allocated()}"
              )

        os.makedirs("logs", exist_ok=True)
        log_file = 'logs/epoch_metrics.csv'
        write_header = not os.path.exists(log_file)

        epoch_result = {
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'val_f1': avg_f1,
            'val_jaccard': jac,
            'val_prauc': prauc,
            'val_ddi_rate': ddi_rate,
            'val_precision': avg_precise,
            'val_recall': avg_recall,
            'avg_med_count': avg_med / count
        }

        df = pd.DataFrame([{k: float(v) if torch.is_tensor(v) else v for k, v in epoch_result.items()}])
        df.to_csv(log_file, mode='a', header=write_header, index=False)

        print(f'epoch{epoch}\n')
        save_path = os.path.join(save_dir, f'best_model_epoch_{best_epoch}_F1_{best_f1:.4f}.pt')
        torch.save(best_model_state, save_path)
        print(f"🎉 Best model saved to {save_path}")

for i in [1]:
    main(i)
