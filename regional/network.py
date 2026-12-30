"""Small source-aware two-branch flux networks, in ground-area units."""
import torch
from torch import nn
import torch.nn.functional as F

WIDTH = 48
NFEAT = 12
NTOKEN = NFEAT+2+3+1
SCALE = 200.


class FluxNet(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in ("point","pool"):
            raise ValueError(mode)
        self.mode = mode
        self.encode = nn.Sequential(nn.Linear(NFEAT,64),nn.SiLU(),nn.Linear(64,WIDTH),
                                    nn.SiLU(),nn.Linear(WIDTH,WIDTH))
        self.canopy = nn.Sequential(nn.Linear(WIDTH,32),nn.SiLU(),nn.Linear(32,2))
        self.soil = nn.Sequential(nn.Linear(WIDTH,32),nn.SiLU(),nn.Linear(32,2))
        if mode!="point":
            self.embedding = nn.Sequential(nn.Linear(NTOKEN,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))
        if mode=="pool":
            self.combine = nn.Sequential(nn.Linear(WIDTH*3,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))
        elif mode!="point":
            raise ValueError(mode)

    def forward(self,x,tokens,valid):
        # Queries cannot attend to other queries, nor are query labels arguments.
        z = self.encode(x)
        if self.mode!="point":
            c = self.embedding(tokens)
            if self.mode=="pool":
                m = (tokens[...,NFEAT+2:NFEAT+5]*valid[...,None]).transpose(1,2)
                z = z+self.combine(((m@c)/m.sum(-1,keepdim=True).clamp_min(1)).flatten(1))
        fc = (x[:,7]+1)/2
        def branch(head,fraction):
            raw = head(z)
            return SCALE*fraction[:,None]*torch.stack((.5+raw[:,0],F.softplus(raw[:,1])),dim=1)
        return torch.cat((branch(self.canopy,fc),branch(self.soil,1.-fc)),1)


def totals(c):
    return c[:,:2]+c[:,2:]


def objective(c,y,forcing):
    """Temperature, VPD, atmospheric pressure and ground-area energies are loss inputs only."""
    ta,vpd,press,ac,as_ = forcing.T
    hc,lec,hs,les = c.T
    data = ((totals(c)-y)/SCALE).square().sum(1)
    s = torch.sigmoid(vpd-1.)
    rc = (hc+lec-ac)/SCALE
    rs = (hs+les-as_)/SCALE
    t = ta-273.15
    slope = 4098*.6108*torch.exp(17.27*t/(t+237.3))/(t+237.3).square()
    pt = 1.26*slope/(slope+.000665*press/1000.)*ac.clamp_min(0)
    return (data+(.25+.15*s)*(rc+rs).square()+(.15-.05*s)*(rc.square()+rs.square())
            +.15*F.relu((lec-pt)/SCALE)).mean()
