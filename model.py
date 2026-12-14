import torch
import torch.nn as nn

class FireCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features=nn.Sequential(

            nn.Conv2d(3,16,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16,32,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),


        )

        self.classifier=nn.Sequential(

            nn.Flatten(),

            nn.Linear(64*16*16,128),
            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(128,2)
        )

    def forward(self,x):
        x=self.features(x)

        x=self.classifier(x)

        return x

if __name__ == "__name__":

    model=FireCNN()
    dummy_input=torch.randn(16,3,128,128)

    output = model(dummy_input)

    print(output.shape)