
import torch
import torch.nn as nn
import torchvision
import torch.nn.functional as F


class PointNetEncoder(nn.Module):
    def __init__(self, channels=3):
        super(PointNetEncoder, self).__init__()
        # Build up dim in stages as show in Fig 3 of paper
        self.conv1 = nn.Conv1d(channels, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(64, 128, 1)
        self.bn2 = nn.BatchNorm1d(128)

        self.conv3 = nn.Conv1d(128, 256, 1)
        self.bn3 = nn.BatchNorm1d(256)

        self.conv4 = nn.Conv1d(256, 512, 1)
        self.bn4 = nn.BatchNorm1d(512)

        self.conv5 = nn.Conv1d(512, 1024, 1)
        self.bn5 = nn.BatchNorm1d(1024)



    def forward(self, x):
        _, _, N = x.size()

        pointfeat = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)

        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)

        x = self.conv5(x)
        x = self.bn5(x)
        x = F.relu(x)

        x = torch.max(x, 2, keepdim=True)[0]


        x = x.view(-1, 1024)
        #x = x.view(-1, 2048, 1).repeat(1, 1, N)

        #print(f"x shape is {x.shape}")
        #print(f"pointfeat shape is {pointfeat.shape}")
        #return torch.cat([x, pointfeat], 1)
        return x