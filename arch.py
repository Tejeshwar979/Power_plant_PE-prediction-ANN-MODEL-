import torch 
import torch.nn as nn 


class ANN(nn.Module) : 
    def __init__(self):
        super(ANN , self).__init__()
        self.model = nn.Sequential(
            nn.Linear(4 , 12) ,
            nn.ReLU() ,
            nn.Linear(12 , 32) , 
            nn.ReLU(),
            nn.Linear(32 , 64),
            nn.ReLU() , 
            nn.Linear(64 , 1)
        )
    def forward(self , x):
        return self.model(x)


