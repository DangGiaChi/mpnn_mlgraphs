from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear

class SimpleMPNN_f(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super().__init__(aggr = "add")
        self.linear_1 = Linear(in_channels, out_channels)
        self.linear_2 = Linear(in_channels, out_channels)
    
    def forward(self, x, edge_index):
        out = self.propagate(edge_index, x=x)
        out = self.linear_2(out)
        out = out + self.linear_1(x)

        return out
    
class SimpleMPNN_g(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super().__init__(aggr = "mean")
        self.linear_1 = Linear(in_channels, out_channels)
        self.linear_2 = Linear(in_channels, out_channels)
    
    def forward(self, x, edge_index):
        out = self.propagate(edge_index, x=x)
        out = self.linear_2(out)
        out = out + self.linear_1(x)

        return out