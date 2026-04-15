import torch
import torch.nn as nn

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()

        def double_conv(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            )

        # Encoder
        self.down_conv1 = double_conv(in_channels, 64)
        self.down_conv2 = double_conv(64, 128)
        self.down_conv3 = double_conv(128, 256)
        self.down_conv4 = double_conv(256, 512)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = double_conv(512, 1024)

        # Decoder
        self.up_transpose4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up_conv4 = double_conv(1024, 512)
        self.up_transpose3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up_conv3 = double_conv(512, 256)
        self.up_transpose2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv2 = double_conv(256, 128)
        self.up_transpose1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv1 = double_conv(128, 64)

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # Nhánh xuống
        c1 = self.down_conv1(x)
        p1 = self.maxpool(c1)
        c2 = self.down_conv2(p1)
        p2 = self.maxpool(c2)
        c3 = self.down_conv3(p2)
        p3 = self.maxpool(c3)
        c4 = self.down_conv4(p3)
        p4 = self.maxpool(c4)

        # Đáy
        bn = self.bottleneck(p4)

        # Nhánh lên + Skip Connections
        u4 = self.up_transpose4(bn)
        m4 = torch.cat([u4, c4], dim=1)
        x4 = self.up_conv4(m4)

        u3 = self.up_transpose3(x4)
        m3 = torch.cat([u3, c3], dim=1)
        x3 = self.up_conv3(m3)

        u2 = self.up_transpose2(x3)
        m2 = torch.cat([u2, c2], dim=1)
        x2 = self.up_conv2(m2)

        u1 = self.up_transpose1(x2)
        m1 = torch.cat([u1, c1], dim=1)
        x1 = self.up_conv1(m1)

        return self.final_conv(x1)