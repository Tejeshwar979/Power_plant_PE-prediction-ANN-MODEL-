import pandas as pd 
import numpy as np  
from arch import ANN 
import argparse 

parser = argparse.ArgumentParser()

parser.add_argument(
    '--exp' , 
    type = int , 
    default = 1 
)

parser.add_argument(
    '--epochs' , 
    type = int , 
    default = 10 
)

args = parser.parse_args()

print(args.exp)


df = pd.read_csv(r"D:\ANN\powerplant_data.csv")

# print(df)

X = df.drop(columns = "PE")  # features  
y = df["PE"]  # output of features  

# print(X)
# print(y) 


from sklearn.model_selection import train_test_split 


X_train , X_test , y_train , y_test = train_test_split(
    X , y , test_size = 0.2 , random_state= 42 
)

from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test) 

# print(X_train_scaled)
# print(X_test_scaled)


import torch 
import torch.nn as nn  

X_train_tensor = torch.tensor(X_train_scaled , dtype = torch.float32)
X_test_tensor = torch.tensor(X_test_scaled , dtype = torch.float32)

y_train_tensor = torch.tensor(y_train.values , dtype = torch.float32 ).view(-1 , 1)
y_test_tensor = torch.tensor(y_test.values , dtype = torch.float32).view(-1 , 1)


from torch.utils.data import DataLoader , TensorDataset  

train_dataset = TensorDataset(X_train_tensor , y_train_tensor)
test_dataset = TensorDataset(X_test_tensor , y_test_tensor)

train_dataloader = DataLoader(train_dataset , shuffle = True , batch_size = 32 )
test_dataloader = DataLoader(test_dataset , shuffle = True , batch_size = 32)

# print(X_train.shape)

device = torch.device("cuda")


import torch.optim as optim  

model = ANN().to(device)

criterion = nn.MSELoss() 

optimizer = optim.Adam(model.parameters())

# train the ANN  

epochs = args.epochs  

model.train()


for epoch in range(epochs): 
    loss_per_epoch = 0.0  
    for xb , yb in train_dataloader : 
        xb = xb.to(device) 
        yb = yb.to(device) 
        optimizer.zero_grad()
        outputs = model(xb) 
        loss = criterion(outputs , yb) 
        loss.backward()
        optimizer.step()
        loss_per_epoch += loss.item() 
    print(f" {epoch + 1} / {epochs} loss = {loss_per_epoch} ")


torch.save(
    model.state_dict() , 
    f"ann_{args.exp}.pth"
)

print("model_saved")


