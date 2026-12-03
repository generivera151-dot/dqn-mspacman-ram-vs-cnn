import torch
from torch import nn
import torch.nn.functional as F


class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.output(x)


if __name__ == "__main__":
    net = DQN(state_dim=128, action_dim=9)
    un_estado = torch.randn(128)
    lote = torch.randn(10, 128)
    print(net(un_estado).shape)
    print(net(lote).shape)