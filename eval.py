from arch import ANN  
import torch 
import torch.nn as nn 

device = torch.device("cuda")

loader = ANN()

loader.load_state_dict(
    torch.load(
    "ann_0.pth" , 
    map_location = device
    )
)

loader.eval()

print("model_loaded")


