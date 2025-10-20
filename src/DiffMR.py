import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from outer_models import RetNetRelPos as RNP
# from outer_models import MolecularGraphNeuralNetwork
from outer_models import GCN
import random
from embedding import ItemEmbedding, PositionalEmbedding, TimestepEmbedding
from outer_models import trd_encoder
torch.manual_seed(1203)

class DiffMR(nn.Module):
    def __init__(self,voc_size,emb_dim=64,nhead=2,device='cpu', max_step=30, increment=5,mpnn_mole=None,ddi_graph=None,ehr_graph=None):
        super().__init__()
        self.device = device
        self.emb_dim = emb_dim
        self.med_dim = emb_dim*2
        self.voc_size = voc_size
        self.nhead = 2
        self.rnp = RNP(emb_dim=emb_dim*4)
        self.diag_emb = nn.Embedding(voc_size[0],emb_dim,padding_idx=0,device=device)
        self.proc_emb = nn.Embedding(voc_size[1],emb_dim,padding_idx=0,device=device)
        self.max_step = max_step  # 新增：扩散总步数
        self.increment = increment  # 新增：扩散步长
        self.dropout = nn.Dropout(p=0.2)
        self.tensor_ddi_adj = torch.FloatTensor(ddi_graph).to(self.device)

        # 新增时间嵌入层
        self.time_embedding = TimestepEmbedding(max_step, emb_dim)

        # 新增去噪编码器
        self.denoise_encoder = nn.TransformerEncoderLayer(emb_dim, nhead, batch_first=True, dropout=0.2, device=device)

        # 新增LayerNorm
        self.layernorm = nn.LayerNorm( self.emb_dim)

        self.final_linear = nn.Sequential(*[nn.Linear(self.med_dim,self.med_dim*4,device=device),
                                           nn.Tanh(),
                                           nn.Linear(self.med_dim*4,self.med_dim*4,device=device),
                                           nn.Tanh(),
                                            nn.Linear(self.med_dim*4, self.med_dim, device=device),
                                           nn.Dropout(0.3)])
        self.final_linear1 = nn.Sequential(*[nn.Linear(self.med_dim, self.med_dim * 4, device=device),
                                            nn.Tanh(),
                                            nn.Linear(self.med_dim * 4, self.med_dim * 4, device=device),
                                            nn.Tanh(),
                                            nn.Linear(self.med_dim * 4, self.med_dim, device=device),
                                            nn.Dropout(0.3)])
        self.med_block = nn.Parameter(torch.randn([self.med_dim,voc_size[2]-1],device=device))
        self.diag_med_block = nn.Parameter(torch.randn([self.emb_dim, voc_size[2] - 1], device=device))
        self.proc_med_block = nn.Parameter(torch.randn([self.emb_dim, voc_size[2] - 1], device=device))

        self.diag_encoder = nn.TransformerEncoderLayer(emb_dim, self.nhead, batch_first=True, dropout=0.2,device=device)
        self.proc_encoder = nn.TransformerEncoderLayer(emb_dim, self.nhead, batch_first=True, dropout=0.2,device=device)
        self.diag_encoder1 = nn.TransformerEncoderLayer(emb_dim, self.nhead, batch_first=True, dropout=0.2,
                                                       device=device)


        self.diag_prob_integ = trd_encoder(emb_dim=int(voc_size[2]-1), device=device)
        self.proc_prob_integ = trd_encoder(emb_dim=int(voc_size[2]-1), device=device)
        self.history_proj = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim)).to(device)

        self.patient_linear = nn.Sequential(*[nn.Linear(self.med_dim, self.med_dim, device=device),
                                              nn.Tanh()
                                              ])
        self.patient_mem_contact = nn.Sequential(*[nn.Linear(self.med_dim*2,self.med_dim*4,device=device),
                                           nn.Tanh(),
                                           nn.Linear(self.med_dim*4,voc_size[2]-1,device=device),
                                           nn.Tanh(),
                                           nn.Dropout(0.2)])

        self.drug_mem_integ = trd_encoder(emb_dim=int(voc_size[2]-1), device=device)

        self.time_embedding = TimestepEmbedding(self.max_step, self.emb_dim)

        self.time_embedding1 = TimestepEmbedding(self.max_step, self.emb_dim)
        self.time_embedding2 = TimestepEmbedding(self.max_step, self.emb_dim)



    def encoder(self,diag_seq,proc_seq,diag_mask=None,proc_mask=None):
        max_diag_num = diag_seq.size()[-1]
        max_proc_num = proc_seq.size()[-1]
        max_visit_num = diag_seq.size()[1]
        batch_size = diag_seq.size()[0]
        diag_seq = self.diag_linear_1(self.diag_emb(diag_seq).view(batch_size * max_visit_num,
                                                                   max_diag_num, self.emb_dim))
        proc_seq = self.proc_linear_1(self.proc_emb(proc_seq).view(batch_size * max_visit_num,
                                                                   max_proc_num, self.emb_dim))
        # 维度统一 [T, 1, dim ]
        diag_rep = self.diag_integ(diag_seq)
        proc_rep = self.proc_integ(proc_seq)
        # PR
        patient_rep = torch.concat([diag_rep, proc_rep], dim=-1)
        patient_rep = self.final_linear(patient_rep)
        return diag_seq,proc_seq,patient_rep, None

    def build_history_context(self, sequence):
        # sequence: [B, T, E]
        # 也可以使用 GRU/Transformer 编码历史，这里为直接使用 + LayerNorm
        return self.layernorm(sequence)

    # 构造 causal mask
    def guided_attention(self, query, context):
        # query: [B, T, E], context: [B, T, E]
        B, T, E = query.size()

        # 计算 attention 分数
        attn_scores = torch.matmul(query, context.transpose(-1, -2)) / math.sqrt(E)  # [B, T, T]

        # 构造 causal mask：上三角为 1，掩码为 True
        mask = torch.triu(torch.ones(T, T, device=query.device), diagonal=1).bool()  # [T, T]

        # 将非法位置设置为 -inf
        attn_scores = attn_scores.masked_fill(mask.unsqueeze(0), float('-inf'))  # [B, T, T]

        attn_weights = torch.softmax(attn_scores, dim=-1)  # [B, T, T]
        attended = torch.matmul(attn_weights, context)  # [B, T, E]
        return attended

    def history_gate_unit(self, patient_rep, all_vst_drug, contacter, his_fuser=None):

        his_seq_mem = patient_rep[:-1]# 将患者表征序列最后一位去掉,然后在第一位填充0,相当于整体往后推一位vst
        # ......
        # ......
        # ......
        return his_seq_mem.reshape(-1, self.voc_size[2] - 1)

    # def cosine_alpha(self, t, max_step=None, s=0.008):
    #     """余弦噪声调度函数"""
    #     if max_step is None:
    #         max_step = self.max_step
    #     t_adjusted = (t + s) / (max_step + s)  # 添加偏移量防止过早起噪
    #     return math.cos(t_adjusted * math.pi / 2) ** 2  # 余弦平方衰减

    def cosine_alpha(self, t, max_step=None, s=0.008):
        """余弦调度: 返回每个时间步的 alpha 值 ∈ [0,1]"""
        if max_step is None:
            max_step = self.max_step
        t = t.float()  # 确保是 float
        t_adjusted = (t + s) / (max_step + s)
        return torch.cos(t_adjusted * math.pi / 2) ** 2
        return denoise_output, feature_output, noisy_item if is_diag else noisy_item1

    def difussion_encoder(self,diag_seq,proc_seq,diag_mask=None,proc_mask=None, eval_mode=False):
        max_diag_num = diag_seq.size()[-1]
        max_proc_num = proc_seq.size()[-1]
        max_visit_num = diag_seq.size()[1]
        batch_size = diag_seq.size()[0]
        diag_seq = self.diag_linear_1(self.diag_emb(diag_seq).view(batch_size * max_visit_num,
                                                                   max_diag_num, self.emb_dim))
        proc_seq = self.proc_linear_1(self.proc_emb(proc_seq).view(batch_size * max_visit_num,
                                                                   max_proc_num, self.emb_dim))
        # ......
        # ......
        # ......

        diag_denoise_output, diag_feature_output, _ = self.sampler(diag_seq, max_diag_num, diag_seq, d_mask_matrix,
                                                                   noisy_item=None, is_diag=True)
        proc_denoise_output, proc_feature_output, _ = self.sampler(proc_seq, max_proc_num, proc_seq, p_mask_matrix,
                                                                   noisy_item=None, is_diag=False)
        diag_seq = self.diag_linear_2(diag_seq)
        proc_seq = self.proc_linear_2(proc_seq)

        return diag_seq, proc_seq


    # The complete code will be released after receiving it
    def decoder(self,diag,proc,ages,gender=None,drug_mem=None,patient_rep=None):

        drug_mem = torch.nn.functional.one_hot(drug_mem.squeeze(dim=0),
                                               num_classes=self.voc_size[2]).sum(dim=-2)[:, 1:].to(torch.float32)

        drug_mem_pad = torch.zeros_like(drug_mem[0]).unsqueeze(dim=0)

        drug_mem = torch.cat([drug_mem_pad, drug_mem], dim=0)[:drug_mem.size()[0]].unsqueeze(dim=0).repeat([
            patient_rep.size()[0], 1, 1]).to(self.device)

        #+++++++++++++++++++++++++++++++++++++++++++++++++++++
        # 诊断手术分别历史增强 然后拼接进行增强 同时进行门控增强 diag(T,max,dim)
        diag_his = diag.sum(dim=-2).reshape(-1,self.emb_dim) # -2表示在倒数第二维聚合
        proc_his = proc.sum(dim=-2).reshape(-1,self.emb_dim)
        # print("diag_his", diag_his.size())
        diag_his = self.diag_his_encoder(diag_his)[0]
        proc_his = self.proc_his_encoder(proc_his)[0]
        his_seq_rep = torch.concat([diag_his,proc_his],dim=-1)
        final_prob_2 = his_seq_rep @ self.his_seq_med_block
        #==============================================

        # Disease view
        patient_rep = patient_rep.squeeze(dim=1)
        his_enhance = self.history_gate_unit(patient_rep, drug_mem, self.patient_mem_contact)
        # ......
        # ......
        # ......
        # +++++++++++++++++++++++++++++++++++++++++++++++++++++
        # Drug view
        # ......
        # ......
        # ......
        # ==============================================

        prob = final_prob_1 + his_enhance + final_prob_2  + final_prob_3 + prob_seq_enhance
        # print("*******", prob.size())
        # prob = final_prob_3 + prob_seq_enhance
        prob = prob.reshape(-1,self.voc_size[2]-1)
        drug_repr = prob
        prob = F.sigmoid(prob)
        neg_pred_prob = torch.matmul(prob.t(), prob)
        batch_neg = 0.0005 * neg_pred_prob.mul(self.tensor_ddi_adj).sum()
        prob_padder = torch.full_like(prob.T[0], 0).unsqueeze(dim=0).T
        prob = torch.cat([prob_padder, prob], dim=-1)

        return prob,prob*prob.T.unsqueeze(dim=-1),drug_repr,batch_neg

    def forward(self, input, eval_mode=None):
        diag_hid, proc_hid, patient_rep, denoise_output, de_diag_rep, de_proc_rep = self.difussion_encoder(input[0],input[1], input[3],input[4])

        if eval_mode:
            # 推理时，先编码，再去噪，最后解码
            denoise_decoder_out = self.decoder(de_diag_rep, de_proc_rep, input[5], input[6], input[2],
                                               patient_rep=denoise_output)
            return denoise_decoder_out, None, denoise_output
        else:
            decoder_out = self.decoder(diag_hid, proc_hid, input[5], input[6], input[2], patient_rep=patient_rep)
            denoise_decoder_out = self.decoder(de_diag_rep, de_proc_rep, input[5], input[6], input[2],
                                               patient_rep=denoise_output)
            return decoder_out, denoise_decoder_out, patient_rep


