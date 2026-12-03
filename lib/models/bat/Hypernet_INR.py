
import torch
import torch.nn as nn
import math


class TemplateAggregator(nn.Module):

    def __init__(self):
        super().__init__()
        self.score = nn.Linear(768,1)

    def forward(self,T):

        w = self.score(T)
        w = torch.softmax(w,dim=1)

        T_agg = (w*T).sum(dim=1)

        return T_agg
    

class HyperNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(768,512),
            nn.GELU(),
            nn.Linear(512,2560)
        )

        self.Aggregator = TemplateAggregator()

    def forward(self,T):
        
        T_agg = self.Aggregator(T)

        theta = self.net(T_agg)

        gamma1 = theta[:,0:256]
        beta1  = theta[:,256:512]

        gamma2 = theta[:,512:768]
        beta2  = theta[:,768:1024]

        gamma3 = theta[:,1024:1792]
        beta3  = theta[:,1792:2560]

        gamma = [gamma1,gamma2,gamma3]
        beta  = [beta1,beta2,beta3]

        return gamma,beta    




class INRModule(nn.Module):

    def __init__(self,
                 search_dim=768,
                 target_dim=8,
                 hidden_dim=256,
                 num_freqs=8):

        super().__init__()

        self.num_freqs = num_freqs

        self.target_proj = nn.Linear(search_dim, target_dim)

        coord_dim = 2 + 2 * 2 * num_freqs
        in_dim = search_dim + target_dim + coord_dim

        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, search_dim)

        self.act = nn.GELU()
        self.sigmoid = nn.Sigmoid()

    def build_target_token(self, T, N):


        target = T.mean(dim=1)
        target = self.target_proj(target)

        target = target.unsqueeze(1)
        target = target.repeat(1, N, 1)

        return target

    def build_coords(self, N, device):

        H = W = int(math.sqrt(N))

        y = torch.linspace(-1, 1, H, device=device)
        x = torch.linspace(-1, 1, W, device=device)

        yy, xx = torch.meshgrid(y, x, indexing="ij")

        coords = torch.stack([xx, yy], dim=-1)
        coords = coords.reshape(-1, 2)

        return coords

    def fourier_encode(self, coords):

        out = [coords]

        for i in range(self.num_freqs):

            freq = 2 ** i
            out.append(torch.sin(freq * coords))
            out.append(torch.cos(freq * coords))

        return torch.cat(out, dim=-1)

    def forward(self, Fs, T, gamma, beta):

        B, N, _ = Fs.shape

        target_token = self.build_target_token(T, N)

        X = torch.cat([Fs, target_token], dim=-1)

        coords = self.build_coords(N, Fs.device)

        coords = self.fourier_encode(coords)

        coords = coords.unsqueeze(0).repeat(B, 1, 1)

        X = torch.cat([X, coords], dim=-1)

        h = self.fc1(X)
        h = h * (1 + gamma[0].unsqueeze(1)) + beta[0].unsqueeze(1)
        h = self.act(h)

        h = self.fc2(h)
        h = h * (1 + gamma[1].unsqueeze(1)) + beta[1].unsqueeze(1)
        h = self.act(h)

        h = self.fc3(h)
        h = h * (1 + gamma[2].unsqueeze(1)) + beta[2].unsqueeze(1)
        W = self.sigmoid(h)
        return h, W
