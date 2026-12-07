#-- coding:UTF-8 --

from __future__ import print_function
import glob
from itertools import chain
import os
import random
from sched import scheduler
import utils
from torch.utils.data import TensorDataset
import numpy as np
import pandas as pd
import torch
import json
import time
#import pytorch_warmup as warmup
from pathlib import Path
import scipy.io as sio
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from linformer import Linformer
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import StepLR,CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import h5py
from sklearn.metrics import cohen_kappa_score
import torch
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import joblib
import pickle
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.manifold import TSNE
from scipy.io import savemat
import os
import gc
import sys
import scipy
import signal
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 避免无中文字体时 matplotlib 刷屏（图中使用英文标注）
warnings.filterwarnings("ignore", message=".*Glyph.*missing from font.*", category=UserWarning)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

NUM_CLASSES = 21
IMG_SPATIAL = 21

batch_size = 256
lr = 1e-4
gamma = 0.9
seed = 42
epochs = 200
history=[]
best_acc = 0.0
best_aa_at_best_oa = 0.0

# // 模型部分

# 多分类损失函数
class MultiBranchLoss(nn.Module):
    def __init__(self, initial_weight_polar=1.0, initial_weight_temporal=1.0, initial_weight_interaction=1.0, initial_weight_vit=1.0, temporal_consistency_weight=0.1):
        super(MultiBranchLoss, self).__init__()

        self.weight_polar = nn.Parameter(torch.tensor(initial_weight_polar))
        self.weight_temporal = nn.Parameter(torch.tensor(initial_weight_temporal))
        self.weight_interaction = nn.Parameter(torch.tensor(initial_weight_interaction))
        self.weight_vit = nn.Parameter(torch.tensor(initial_weight_vit))
        self.temporal_consistency_weight = temporal_consistency_weight
        self.cross_entropy_loss = nn.CrossEntropyLoss()

        # 使用权重组合损失
        total_loss = (
            self.weight_polar * polar_loss +
            self.weight_temporal * temporal_loss +
            self.weight_interaction * interaction_loss +
            self.weight_vit * vit_loss +
            self.temporal_consistency_weight * temporal_consistency_loss
        )

        return total_loss
    
class ResidualBlock3D(nn.Module):
    def __init__(self, inchannel, outchannel, stride=1):
        super(ResidualBlock3D, self).__init__()

        self.left = nn.Sequential(
            nn.Conv3d(inchannel, outchannel, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm3d(outchannel),
            nn.ReLU(inplace=True),
            nn.Conv3d(outchannel, outchannel, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(outchannel)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or inchannel != outchannel:
            self.shortcut = nn.Sequential(
                nn.Conv3d(inchannel, outchannel, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(outchannel)
            )
 
    def forward(self, x):
        out = self.left(x)
        out = F.relu(out)
        return out
    
# 时序交互模块
class TwoTimePeriodInteractionModule(nn.Module):
    def __init__(self):
        super(TwoTimePeriodInteractionModule, self).__init__()

    def forward(self, time_period1, time_period2):
        interaction_features = []

        # 遍历第一个时间段的每个特征图
        for i in range(time_period1.size(1)):
            # 对第一个时间段的每个特征图与第二个时间段的所有特征图进行相乘
            multiplied_feature = time_period1[:, i:i+1, :, :] * time_period2

            # 将结果加入列表
            interaction_features.append(multiplied_feature)

        # 将所有特征图级联在一起
        combined_feature = torch.cat(interaction_features, dim=1)

        return combined_feature

class ResidualBlockTI(nn.Module):
    def __init__(self, inchannel, outchannel, stride=1):
        super(ResidualBlockTI, self).__init__()

        self.left = nn.Sequential(
            nn.Conv2d(inchannel, outchannel, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(outchannel),
            nn.ReLU(inplace=True),
            nn.Conv2d(outchannel, outchannel, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(outchannel)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or inchannel != outchannel:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(outchannel)
            )
 
    def forward(self, x):
        out = self.left(x)
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class DDprTDViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, transformer, pool = 'cls', channels = 3,combine_channels):
        super().__init__()
        assert image_size % patch_size == 0, 'image dimensions must be divisible by the patch size'
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'
        # self.inchannel2d=32
        self.inchannel3dT=32
        self.inchannel3dP=32
        self.inchannelTI=108
       
        self.drop=nn.Dropout(0.1)
       
        self.convt1 = nn.Conv3d(6,32,(3,3,3),stride=(1,1,1),padding=(1,1,1))
        self.bn1 = nn.BatchNorm3d(32)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = self.make_layer3dT(ResidualBlock3D, 64,  2, stride=1)
        self.bn2 = nn.BatchNorm3d(64)
        self.conv3 = self.make_layer3dT(ResidualBlock3D, 128,  2, stride=1)
        self.bn3 = nn.BatchNorm3d(128)
        self.conv4 = nn.Conv3d(128,256,(3,3,3),stride=(1,1,1),padding=(1,0,0))
        self.bn4 = nn.BatchNorm3d(256)
        self.pool1 =  nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(1, 2, 2), padding=(0, 0, 0))
        self.poolT =  nn.AvgPool3d(kernel_size=(5, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        self.fc1=nn.Linear(256, 2048)
        self.fc2=nn.Linear(128,num_classes)

        self.convp1 = nn.Conv3d(5,32,(3,3,3),stride=(1,1,1),padding=(1,1,1))
        self.bn1P = nn.BatchNorm3d(32)
        self.reluP = nn.ReLU(inplace=True)
        self.conv2P = self.make_layer3dP(ResidualBlock3D, 64,  2, stride=1)
        self.bn2P = nn.BatchNorm3d(64)
        self.conv3P = self.make_layer3dP(ResidualBlock3D, 128,  2, stride=1)
        self.bn3P = nn.BatchNorm3d(128)
        self.conv4P = nn.Conv3d(128,256,(3,3,3),stride=(1,1,1),padding=(1,0,0))
        self.bn4P = nn.BatchNorm3d(256)
        self.pool1P =  nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(1, 2, 2), padding=(0, 0, 0))
        self.poolP =  nn.AvgPool3d(kernel_size=(6, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        self.fc1P=nn.Linear(256, 2048)
        self.fc2P=nn.Linear(128,num_classes)

        self.TIFC=TwoTimePeriodInteractionModule()
        self.convTI1 = self.make_layerTI(ResidualBlockTI, 256,  2, stride=1)
        self.bnTI1 = nn.BatchNorm2d(256)
        self.convTI2 = self.make_layerTI(ResidualBlockTI, 128,  2, stride=1)
        self.bnTI2 = nn.BatchNorm2d(128)

        num_patches = (image_size // patch_size) ** 2
        patch_dim = combine_channels * patch_size ** 2
        # print(patch_dim)

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_size, p2 = patch_size),
            nn.Linear(patch_dim, dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.transformer = transformer

        self.pool = pool
        self.to_latent = nn.Identity()

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )
    
    def make_layer3dT(self, block, channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)   #strides=[1,1]
        layers = []
        for stride in strides:
            layers.append(block(self.inchannel3dT, channels, stride))
            self.inchannel3dT = channels
        return nn.Sequential(*layers)
    
    def make_layer3dP(self, block, channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)   #strides=[1,1]
        layers = []
        for stride in strides:
            layers.append(block(self.inchannel3dP, channels, stride))
            self.inchannel3dP = channels
        return nn.Sequential(*layers)
    
    def make_layerTI(self, block, channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)   #strides=[1,1]
        layers = []
        for stride in strides:
            layers.append(block(self.inchannelTI, channels, stride))
            self.inchannelTI = channels
        return nn.Sequential(*layers)
    
    def forward(self, img2, imgt, imgp, return_latent=False):

        p3d = imgp
        t3d = imgt

        out = self.convt1(t3d)
        # print("out.shape----------",out.shape)
        out = self.bn1(out)
        out = self.relu(out)      
        out = self.conv2(out)
        # print("out.shape----------",out.shape)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        # print("out.shape----------",out.shape)
        out = self.bn3(out)
        # print("out.shape----------",out.shape)
        out = self.relu(out)
        # print("out.shape----------",out.shape)
        out = self.poolT(out)
        # print("out.shape----------",out.shape)
        out= np.squeeze(out)
        # print("out.shape----------",out.shape)

        out1 = self.convp1(p3d)
        out1 = self.bn1P(out1)
        out1 = self.reluP(out1)   
        out1 = self.conv2P(out1)
        out1 = self.bn2P(out1)
        out1 = self.reluP(out1)
        out1 = self.conv3P(out1)
        out1 = self.bn3P(out1)
        out1 = self.reluP(out1)
        out1 = self.poolP(out1)
        out1= np.squeeze(out1)
        # print("out1.shape----------",out1.shape)
       
        time_period1 = img2[:,0:6,:,:]
        time_period2 = img2[:,6:12,:,:]
        time_period3 = img2[:,12:18,:,:]
        time_period4 = img2[:,18:24,:,:]

        y12 = self.TIFC(time_period1,time_period2)
        y23 = self.TIFC(time_period2,time_period3)
        y34 = self.TIFC(time_period3,time_period4)
        y2 = torch.cat([y12,y23,y34],dim=1)
        y2 = self.convTI1(y2)
        y2 = self.bnTI1(y2)
        y2 = self.relu(y2)
        y2 = self.convTI2(y2)
        y2 = self.bnTI2(y2)
        y2 = self.relu(y2)
        y2 = self.drop(y2)
        # print("y2.shape----------",y2.shape)

        # print(out.shape)  # 打印 out 的形状
        # print(out1.shape) # 打印 out1 的形状
        # print(y2.shape)   # 打印 y2 的形状

        x= torch.cat([out,out1,y2],dim=1)
        # print(x.shape)  # 打印 x 的形状
        x = self.to_patch_embedding(x)
        b, n, _ = x.shape
        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b = b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.transformer(x)
        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]
        # print("x.shape----------",x.shape)
        x = self.to_latent(x)
        # print("x.shape----------",x.shape)

        # 在这里添加计算out, out1, y2的损失
        out_pooled = torch.mean(out, dim=(2, 3))  # 形状从[8,128,21,21]变为 [8, 128]
        out1_pooled = torch.mean(out1, dim=(2, 3))
        y2_pooled = torch.mean(y2, dim=(2, 3))
        latent = x
        vitloss = self.mlp_head(x)
        out = self.mlp_head(out_pooled)
        out1 = self.mlp_head(out1_pooled)
        y2 = self.mlp_head(y2_pooled)
        if return_latent:
            return vitloss, out, out1, y2, latent
        return vitloss, out, out1, y2


def trans_to_dat(matA):
    trainx=np.array(matA)
    trainx=np.nan_to_num(trainx)
    trainx=np.squeeze(trainx)
    trainx=torch.tensor(trainx).float()
    return trainx

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
seed_everything(seed)

efficient_transformer = Linformer(
    dim=128,
    seq_len=(IMG_SPATIAL // 1) ** 2 + 1,  # H*W patches + cls
    depth=6,
    heads=8,
    k=64
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DDprTDViT(
    dim=128,
    image_size=IMG_SPATIAL,
    patch_size=1,
    num_classes=NUM_CLASSES,
    transformer=efficient_transformer,
    channels=30,
    combine_channels=384,
    ).to(device)
print("Using device:", device)


# 初始化损失函数
loss_fn = MultiBranchLoss()


# 确保保存结果的目录存在
savepath = './result'
if not os.path.exists(savepath):
    os.makedirs(savepath)

txtfile=os.path.join(savepath,'log.txt')

# 步骤1：加载.mat文件
# 步骤1：加载.mat文件
DataPath1 = './FQ13_1%/FQ13_1%/TrainData/TrainData.mat'
DataPath2 = './FQ13_1%/FQ13_1%/ValidationData/TrainData.mat'
traindata = h5py.File(DataPath1)
valdata = h5py.File(DataPath2)


def _check_label_tensor(y_tensor, num_classes, tag):
    """类别须为 0..num_classes-1 的整数索引（one-hot 时检查 argmax）。缺失类别仅警告。"""
    if y_tensor.dim() == 1:
        idx = y_tensor.long()
    else:
        idx = torch.argmax(y_tensor, dim=1)
    tmin = int(idx.min())
    tmax = int(idx.max())
    if tmin < 0 or tmax >= num_classes:
        raise ValueError(
            "%s: 类别索引越界 [%d,%d]，需落在 [0,%d)。请检查 .mat 是否从 1 开始编号或类别数 NUM_CLASSES 设置。"
            % (tag, tmin, tmax, num_classes - 1)
        )
    present = set(torch.unique(idx).cpu().tolist())
    missing = [i for i in range(num_classes) if i not in present]
    if missing:
        print("[警告] %s: 以下类别在本划分中样本数为 0（指标仍按 %d 类计算）: %s" % (tag, num_classes, missing))


train_data = np.array(traindata['TrainData'])
train_labels = np.array(traindata['TrainLabelPro'])
test_data = np.array(valdata['TrainData'])
test_labels = np.array(valdata['TrainLabelPro'])


x_train = np.transpose(train_data,(4,0,3,1,2)) # 训练样本数据，形状为[15652, 6, 5 11, 11,]
x_train1 = np.transpose(train_data,(4,3,0,1,2)) # 训练样本数据，形状为[15652, 6, 5 11, 11,]
x_test = np.transpose(test_data,(4,0,3,1,2)) # 训练标签数据，形状为[15652, 11]
x_test1 = np.transpose(test_data,(4,3,0,1,2)) # 训练标签数据，形状为[15652, 11]
y_train = np.transpose(train_labels ,(1,0))
y_test = np.transpose(test_labels,(1,0))


trainx2D = x_train.reshape((x_train.shape[0], 30, 21, 21))
trainx3D=x_train
trainx3D1 = x_train1

trainx2D=trans_to_dat(trainx2D)
trainx3D=trans_to_dat(trainx3D)
trainx3D1=trans_to_dat(trainx3D1)
trainy=trans_to_dat(y_train)
# print(trainx2D.shape)
# print(trainx3D.shape)
# print(trainx3D1.shape)

dataset_train=TensorDataset(trainx2D,trainx3D,trainx3D1,trainy)

testx2D=x_test.reshape((x_test.shape[0], 30, 21, 21))
testx3D=x_test
testx3D1=x_test1

testx2D=np.nan_to_num(testx2D)
testx3D=np.nan_to_num(testx3D)
testx3D1=np.nan_to_num(testx3D1)

testy=np.squeeze(y_test)
testx2D=torch.tensor(testx2D)
testx2D=testx2D.float()
testx3D=torch.tensor(testx3D)
testx3D=testx3D.float() 
testx3D1=torch.tensor(testx3D1)
testx3D1=testx3D1.float() 
testy=torch.tensor(testy)
testy=testy.long()
dataset_val=TensorDataset(testx2D,testx3D,testx3D1,testy)

_check_label_tensor(trainy, NUM_CLASSES, "训练集 TrainLabelPro")
_check_label_tensor(testy, NUM_CLASSES, "验证集 TrainLabelPro")

traindata.close()
valdata.close()

output_dir = "./models/"
os.makedirs(output_dir, exist_ok=True)
train_data_size = len(dataset_train)
valid_data_size = len(dataset_val)

# num_workers=0：避免多进程 DataLoader 在 Ctrl+C / SIGTERM 时难以退出
train_loader = torch.utils.data.DataLoader(
    dataset=dataset_train,
    batch_size=batch_size,
    drop_last=False,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)

valid_loader = torch.utils.data.DataLoader(
    dataset=dataset_val,
    batch_size=batch_size,
    drop_last=False,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)

num_steps = len(train_loader) * epochs
# 多分支损失里的可学习权重需一并优化
optimizer = optim.Adam(list(model.parameters()) + list(loss_fn.parameters()), lr=lr)
# T_max = 总优化步数；必须在每个 batch 后 step 一次（见训练循环）
scheduler = CosineAnnealingLR(optimizer, T_max=max(1, num_steps))

# 最近一次完整验证集评估（用于中断/退出时仍写出图表）
last_eval_state = {"y_true": None, "y_pred": None, "features": None}
_eval_dumped_interrupt = False


def _iou_per_class_from_cm(cm):
    """多分类：各类别 IoU = TP / (TP+FP+FN)，对角线为 TP。"""
    n = cm.shape[0]
    ious = []
    for c in range(n):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        denom = tp + fp + fn
        ious.append(tp / denom if denom > 0 else float("nan"))
    return np.array(ious)


def compute_oa_aa(y_true, y_pred, num_classes):
    """OA（Overall Accuracy）：全体样本中预测正确的比例 = trace(cm) / sum(cm)，与 accuracy_score 一致。
    AA（Average Accuracy）：每一类「该类被正确分类的比例」（即该类 recall / 生产者精度）的算术平均；
    仅对真实标签中至少出现一次的类别求平均（验证集中无样本的类别不参与）。"""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) == 0:
        return 0.0, 0.0
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    total = float(np.sum(cm))
    oa = float(np.trace(cm) / total) if total > 0 else 0.0
    row_sums = cm.sum(axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class_recall = np.divide(
            np.diag(cm).astype(np.float64),
            row_sums,
            out=np.zeros(num_classes, dtype=np.float64),
            where=row_sums > 0,
        )
    present = row_sums > 0
    aa = float(np.mean(per_class_recall[present])) if np.any(present) else 0.0
    return oa, aa


def compute_miou_mf1(y_true, y_pred, num_classes):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    ious = _iou_per_class_from_cm(cm)
    miou = float(np.nanmean(ious))
    mf1 = float(f1_score(y_true, y_pred, average="macro", labels=list(range(num_classes)), zero_division=0))
    return miou, mf1


def _discrete_cmap(n_classes):
    """为散点图提供与类别数一致的颜色条（对 tab20 重采样，避免固定 20 格与 num_classes 不一致）。"""
    n = max(2, int(n_classes))
    try:
        return matplotlib.colormaps["tab20"].resampled(n)
    except (AttributeError, KeyError, TypeError):
        return plt.cm.get_cmap("tab20", n)


def save_checkpoint(path, epoch_idx, model, optimizer, scheduler, loss_module, is_best=False):
    """仅保存 state_dict，避免 torch.save(整模型) 在加载时出现 Missing key(s) in state_dict。"""
    payload = {
        "epoch": int(epoch_idx),
        "num_classes": NUM_CLASSES,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "loss_fn_state_dict": loss_module.state_dict(),
        "is_best": bool(is_best),
    }
    torch.save(payload, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, loss_module=None, device=None):
    """从 checkpoint 恢复；optimizer/scheduler/loss_fn 可为 None 仅推理加载模型。"""
    dev = device or torch.device("cpu")
    try:
        ckpt = torch.load(path, map_location=dev, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=dev)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    if loss_module is not None and "loss_fn_state_dict" in ckpt:
        loss_module.load_state_dict(ckpt["loss_fn_state_dict"], strict=True)
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt.get("epoch", -1)


def save_evaluation_outputs(y_true, y_pred, features, out_dir, tag, num_classes, print_report=True):
    """Confusion matrices, optional t-SNE, metrics tables. Rows=true, cols=pred (sklearn convention)."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) == 0:
        print("[save_evaluation_outputs] 无标签数据，跳过。")
        return
    os.makedirs(out_dir, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    oa_g, aa_g = compute_oa_aa(y_true, y_pred, num_classes)
    miou_g, mf1_g = compute_miou_mf1(y_true, y_pred, num_classes)
    kappa_g = float(cohen_kappa_score(y_true, y_pred))

    title_metrics = (
        "Confusion matrix (counts) %s\n"
        "rows=true / cols=pred | OA=%.4f AA=%.4f Kappa=%.4f mIoU=%.4f mF1=%.4f"
        % (tag, oa_g, aa_g, kappa_g, miou_g, mf1_g)
    )

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title_metrics, fontsize=11)
    cb = plt.colorbar(im, ax=ax)
    cb.set_label("count (diag=correct; row sum=support per true class)")
    tick_marks = np.arange(num_classes)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_ylabel("True class")
    ax.set_xlabel("Predicted class")
    cmax = float(cm.max()) if cm.size else 1.0
    thresh = cmax / 2.0 if cmax > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(int(cm[i, j]), "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=5,
            )
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix_counts_%s.png" % tag), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 行归一化：每行除以该类真实样本数 → 对角线即各类 recall，与 AA 定义一致
    row_sums = cm.sum(axis=1, dtype=np.float64)
    cm_row_norm = np.divide(
        cm.astype(np.float64),
        row_sums[:, np.newaxis],
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums[:, np.newaxis] > 0,
    )
    fig_rn, ax_rn = plt.subplots(figsize=(14, 12))
    im_rn = ax_rn.imshow(cm_row_norm, interpolation="nearest", cmap=plt.cm.RdYlGn, vmin=0.0, vmax=1.0)
    ax_rn.set_title(
        "Row-normalized confusion %s\ndiag=recall; AA(mean recall over present classes)=%.4f"
        % (tag, aa_g),
        fontsize=11,
    )
    cb_rn = plt.colorbar(im_rn, ax=ax_rn)
    cb_rn.set_label("row-normalized proportion (each row sums to 1)")
    ax_rn.set_xticks(tick_marks)
    ax_rn.set_yticks(tick_marks)
    ax_rn.set_ylabel("True class")
    ax_rn.set_xlabel("Predicted class")
    for i in range(cm_row_norm.shape[0]):
        if row_sums[i] <= 0:
            continue
        for j in range(cm_row_norm.shape[1]):
            ax_rn.text(
                j, i, "%.2f" % cm_row_norm[i, j],
                ha="center", va="center",
                color="black" if cm_row_norm[i, j] < 0.55 else "white",
                fontsize=5,
            )
    ax_rn.set_aspect("equal")
    fig_rn.tight_layout()
    fig_rn.savefig(os.path.join(out_dir, "confusion_matrix_row_norm_%s.png" % tag), dpi=150, bbox_inches="tight")
    plt.close(fig_rn)

    target_names = ["class_%d" % i for i in range(num_classes)]
    report_txt = classification_report(
        y_true, y_pred,
        labels=list(range(num_classes)),
        target_names=target_names,
        digits=4,
        zero_division=0,
    )
    report_path = os.path.join(out_dir, "classification_report_%s.txt" % tag)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_txt)
    if print_report:
        print("\n--- classification_report (%s) ---\n%s" % (tag, report_txt))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred,
        labels=list(range(num_classes)),
        zero_division=0,
    )
    df_metrics = pd.DataFrame({
        "class_id": list(range(num_classes)),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "support": sup.astype(int),
    })
    df_metrics.to_csv(os.path.join(out_dir, "per_class_metrics_%s.csv" % tag), index=False, encoding="utf-8-sig")

    with open(os.path.join(out_dir, "oa_aa_%s.txt" % tag), "w", encoding="utf-8") as gf:
        gf.write("OA (Overall Accuracy): %.6f\n" % oa_g)
        gf.write("AA (Average Accuracy, mean class recall): %.6f\n" % aa_g)
        gf.write("Kappa: %.6f\n" % kappa_g)
        gf.write("mIoU: %.6f\n" % miou_g)
        gf.write("mF1 (macro): %.6f\n" % mf1_g)

    if features is not None:
        feat = np.asarray(features)
        if feat.ndim > 2:
            feat = feat.reshape(len(feat), -1)
        n_all = feat.shape[0]
        max_tsne = 5000
        rng = np.random.default_rng(seed)
        if n_all > max_tsne:
            idx = rng.choice(n_all, size=max_tsne, replace=False)
        else:
            idx = np.arange(n_all)
        X = feat[idx]
        yt = y_true[idx]
        if len(X) >= 4:
            perp = min(30, max(5, len(X) // 4))
            perp = min(perp, len(X) - 1)
            tsne = TSNE(
                n_components=2,
                init="pca",
                learning_rate=200,
                random_state=seed,
                perplexity=perp,
            )
            Z = tsne.fit_transform(X)
        elif len(X) >= 2:
            from sklearn.decomposition import PCA
            Z = PCA(n_components=2, random_state=seed).fit_transform(X)
        else:
            Z = None
        if Z is not None:
            fig2, ax2 = plt.subplots(figsize=(11, 9))
            cmap_sc = _discrete_cmap(num_classes)
            sc = ax2.scatter(
                Z[:, 0], Z[:, 1],
                c=yt,
                cmap=cmap_sc,
                vmin=0,
                vmax=num_classes - 1,
                s=10,
                alpha=0.8,
                edgecolors="none",
            )
            ax2.set_title(
                "t-SNE of latent features %s (n=%d)\ncolor=ground-truth class id (visualization only)"
                % (tag, len(X)),
                fontsize=11,
            )
            ax2.set_xlabel("t-SNE dim 1")
            ax2.set_ylabel("t-SNE dim 2")
            cbar = fig2.colorbar(sc, ax=ax2, ticks=np.arange(num_classes))
            cbar.set_label("true class id")
            fig2.tight_layout()
            fig2.savefig(os.path.join(out_dir, "tsne_%s.png" % tag), dpi=150, bbox_inches="tight")
            plt.close(fig2)
    print("[save_evaluation_outputs] 已写入目录: %s (tag=%s)" % (out_dir, tag))


def _save_eval_from_last_state(tag="interrupt"):
    global _eval_dumped_interrupt
    if last_eval_state["y_true"] is None or len(last_eval_state["y_true"]) == 0:
        print("[中断/退出] 尚无完整验证结果可保存（未完成任一轮验证）。")
        return
    save_evaluation_outputs(
        last_eval_state["y_true"],
        last_eval_state["y_pred"],
        last_eval_state["features"],
        savepath,
        tag,
        NUM_CLASSES,
        print_report=True,
    )
    _eval_dumped_interrupt = True


# 不在信号处理函数里做 IO/绘图（会死锁或吞掉 Ctrl+C）；SIGTERM 仅置位，主循环内保存
_stop_requested = False


def _on_sigterm(signum, frame):
    global _stop_requested
    _stop_requested = True
    print("\n[SIGTERM] will stop after current batch (Linux/docker kill)", file=sys.stderr)


try:
    signal.signal(signal.SIGTERM, _on_sigterm)
except (AttributeError, ValueError, OSError):
    pass

best_epoch = 0

for epoch in range(epochs):
        try:
            epoch_start = time.time()
            print("Epoch: {}/{}".format(epoch+1, epochs))
            model.train()
            train_loss = 0.0
            train_correct = 0
            valid_loss = 0.0
            valid_correct = 0
            train_all_labels = []
            train_all_preds = []
    
            for i, (inputs1,inputs2,inputs3,labels) in enumerate(train_loader):
                if _stop_requested:
                    print("\n[SIGTERM] stopping training loop…")
                    raise KeyboardInterrupt
                inputs1 = inputs1.to(device, non_blocking=True)
                inputs2 = inputs2.to(device, non_blocking=True)
                inputs3 = inputs3.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                optimizer.zero_grad()
    
                vitloss, out, out1, y2 = model(inputs1, inputs2, inputs3)
                # loss_fn(vit, labels, polar, temporal, interaction)：out1=极化3D分支，out=时序3D分支，y2=2D交互分支
                loss = loss_fn(vitloss, labels, out1, out, y2)
    
                loss.backward()
                optimizer.step()
                scheduler.step()
    
                train_loss += loss.item() * inputs1.size(0)
    
                predictions = torch.argmax(vitloss, 1)
                target_idx = torch.argmax(labels, dim=1)
                correct_counts = torch.sum(predictions == target_idx)
                train_correct += int(correct_counts.item())
                train_all_labels.extend(target_idx.cpu().numpy().tolist())
                train_all_preds.extend(predictions.cpu().numpy().tolist())
    
            avg_train_loss = train_loss / train_data_size
            avg_train_acc = train_correct / float(train_data_size)
            oa_train, aa_train = compute_oa_aa(train_all_labels, train_all_preds, NUM_CLASSES)
    
            is_last_epoch = epoch == epochs - 1
            model.eval()
            all_labels = []
            all_predictions = []
            all_features = []
            val_features = None
    
            with torch.inference_mode():
                for j, (inputs1, inputs2, inputs3, labels) in enumerate(valid_loader):
                    inputs1 = inputs1.to(device, non_blocking=True)
                    inputs2 = inputs2.to(device, non_blocking=True)
                    inputs3 = inputs3.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
    
                    if is_last_epoch:
                        vitloss, out, out1, y2, latent = model(inputs1, inputs2, inputs3, return_latent=True)
                    else:
                        vitloss, out, out1, y2 = model(inputs1, inputs2, inputs3, return_latent=False)
    
                    vloss = loss_fn(vitloss, labels, out1, out, y2)
                    valid_loss += float(vloss.item()) * inputs1.size(0)
    
                    predictions = torch.argmax(vitloss, 1)
                    target_idx = torch.argmax(labels, dim=1)
                    correct_counts = torch.sum(predictions == target_idx)
                    valid_correct += int(correct_counts.item())
    
                    all_labels.extend(target_idx.cpu().numpy())
                    all_predictions.extend(predictions.cpu().numpy())
                    if is_last_epoch:
                        all_features.append(latent.cpu().numpy())
    
            if is_last_epoch and all_features:
                val_features = np.concatenate(all_features, axis=0)
            else:
                val_features = None
    
            avg_valid_loss = valid_loss / valid_data_size
            avg_valid_acc = valid_correct / float(valid_data_size)
    
            # 计算Kappa值
            kappa = cohen_kappa_score(all_labels, all_predictions)
            oa_val, aa_val = compute_oa_aa(all_labels, all_predictions, NUM_CLASSES)
            miou, mf1 = compute_miou_mf1(all_labels, all_predictions, NUM_CLASSES)
            last_eval_state["y_true"] = np.asarray(all_labels)
            last_eval_state["y_pred"] = np.asarray(all_predictions)
            last_eval_state["features"] = val_features
    
            eval_tag = "epoch_%03d" % (epoch + 1)
            save_evaluation_outputs(
                all_labels,
                all_predictions,
                val_features,
                savepath,
                eval_tag,
                NUM_CLASSES,
                print_report=False,
            )
    
            # 将每一轮的损失与指标记录下来（val OA 与 avg_valid_acc 应一致）
            history.append([
                avg_train_loss, avg_valid_loss,
                oa_train, aa_train, oa_val, aa_val,
                miou, mf1,
            ])
    
            ck_last = os.path.join(savepath, "checkpoint_epoch_%04d.pt" % (epoch + 1))
            save_checkpoint(ck_last, epoch, model, optimizer, scheduler, loss_fn, is_best=False)
    
            if best_acc < oa_val:
                best_acc = oa_val
                best_aa_at_best_oa = aa_val
                best_epoch = epoch + 1
                ck_best = os.path.join(savepath, "checkpoint_best.pt")
                save_checkpoint(ck_best, epoch, model, optimizer, scheduler, loss_fn, is_best=True)
            epoch_end = time.time()
    
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            # 打印：Train/Val 的 OA、AA；Val 的 mIoU、mF1（验证集 OA 即原 Accuracy 含义）
            print(
                "Epoch: {:03d}, Train — Loss: {:.4f}, OA: {:.4f}, AA: {:.4f} | "
                "Val — Loss: {:.4f}, OA: {:.4f}, AA: {:.4f}, mIoU: {:.4f}, mF1: {:.4f} | Time: {:.4f}s".format(
                    epoch + 1,
                    avg_train_loss, oa_train, aa_train,
                    avg_valid_loss, oa_val, aa_val, miou, mf1,
                    epoch_end - epoch_start,
                )
            )
            print(" Kappa: {:.4f}".format(kappa))
            print("Best OA (validation): {:.4f} at epoch {:03d}".format(best_acc, best_epoch))
            with open(txtfile, "a") as myfile:
                myfile.write(
                    "epoch:%s , train_loss: %s , train_OA: %s , train_AA: %s , "
                    "val_loss: %s , val_OA: %s , val_AA: %s , mIoU: %s , mF1: %s , kappa: %s , "
                    "Best_Epoch: %s , Best_val_OA: %s\n"
                    % (
                        str(epoch),
                        str(avg_train_loss),
                        str(oa_train),
                        str(aa_train),
                        str(avg_valid_loss),
                        str(oa_val),
                        str(aa_val),
                        str(miou),
                        str(mf1),
                        str(kappa),
                        str(best_epoch),
                        str(best_acc),
                    )
                )
        except KeyboardInterrupt:
            print("\n捕获 KeyboardInterrupt，保存最近一次完整验证评估结果…")
            _save_eval_from_last_state("keyboard_interrupt")
            raise

# 训练正常结束：写出最佳 OA 及该轮对应的 AA 等指标摘要
summary_path = os.path.join(savepath, "best_metrics_summary.txt")
with open(summary_path, "w", encoding="utf-8") as sf:
    sf.write(
        "验证集最佳 OA (Overall Accuracy): %.6f\n" % best_acc
        + "对应 epoch: %d\n" % best_epoch
        + "该 epoch 的验证集 AA (Average Accuracy): %.6f\n" % best_aa_at_best_oa
        + "说明: OA = 混淆矩阵对角线之和/总样本数; AA = 各类 recall(生产者精度)对「有样本的类」取平均\n"
    )
print("[结束] 已写入: %s" % summary_path)
# 加载示例: load_checkpoint("result/checkpoint_best.pt", model, loss_module=loss_fn, device=device)
