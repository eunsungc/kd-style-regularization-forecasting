import torch
from torch import nn
from torch.nn import functional as F

class FullLSTM(nn.Module):
    def __init__(self,h=4):
        super().__init__();self.h=h
        self.e1=nn.LSTM(973,300,batch_first=True);self.e2=nn.LSTM(300,150,batch_first=True)
        self.d1=nn.LSTM(150,150,batch_first=True);self.d2=nn.LSTM(150,300,batch_first=True)
        self.head=nn.Linear(300,1)
    def forward(self,x):
        a,_=self.e1(x);a,_=self.e2(a);a=a[:,-1:,].expand(-1,self.h,-1).contiguous()
        a,_=self.d1(a);a,_=self.d2(a);return self.head(a).squeeze(-1)

class SmallLSTM(nn.Module):
    def __init__(self,h=4):
        super().__init__();self.h=h
        self.e1=nn.LSTM(973,75,batch_first=True);self.e2=nn.LSTM(75,40,batch_first=True)
        self.d1=nn.LSTM(40,40,batch_first=True);self.d2=nn.LSTM(40,75,batch_first=True)
        self.head=nn.Linear(75,1)
    def forward(self,x):
        a,_=self.e1(x);a,_=self.e2(a);a=a[:,-1:,].expand(-1,self.h,-1).contiguous()
        a,_=self.d1(a);a,_=self.d2(a);return self.head(a).squeeze(-1)

class MLP(nn.Module):
    def __init__(self,h=4):
        super().__init__();assert h==4
        self.fc1=nn.Linear(4865,128);self.fc2=nn.Linear(128,64);self.head=nn.Linear(64,4)
    def forward(self,x):
        return self.head(F.relu(self.fc2(F.relu(self.fc1(x.flatten(1))))))

def new_model(name): return {"full_lstm":FullLSTM,"small_lstm":SmallLSTM,"mlp":MLP}[name]()
