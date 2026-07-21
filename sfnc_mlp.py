import torch
import torch.nn as nn

# Define the MLP architecture
class SFNCMLP(nn.Module):
    def __init__(self, input_size=1378, hidden_size=1100, output_size=1024):
        super(SFNCMLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)  
        self.relu = nn.ReLU() 
        self.fc2 = nn.Linear(hidden_size, output_size)  

    def forward(self, x):
        x = self.fc1(x)  
        x = self.relu(x)  
        x = self.fc2(x)  
        return x

#Initialize the model
model = SFNCMLP()

