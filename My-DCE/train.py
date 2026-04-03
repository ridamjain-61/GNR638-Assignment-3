import os
import argparse
import torch
from torch.utils.data import DataLoader
from model import DCENet
from loss import SpatialConsistencyLoss, ColorConstancyLoss, ExposureControlLoss, TVLoss
from dataset import LowLightDataset

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    os.makedirs(args.snapshots_folder, exist_ok=True)

    net = DCENet().to(device)
    
    # Initialize weights
    def weights_init(m):
        if isinstance(m, torch.nn.Conv2d):
            m.weight.data.normal_(0.0, 0.02)
        elif isinstance(m, torch.nn.BatchNorm2d):
            m.weight.data.normal_(1.0, 0.02)
            m.bias.data.fill_(0)
    net.apply(weights_init)

    if args.load_pretrain:
        net.load_state_dict(torch.load(args.pretrain_dir, map_location=device))

    dataset = LowLightDataset(args.data_path)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    # Losses
    L_spa = SpatialConsistencyLoss().to(device)
    L_color = ColorConstancyLoss().to(device)
    L_exp = ExposureControlLoss(16, 0.6).to(device)
    L_TV = TVLoss().to(device)

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    net.train()
    for epoch in range(args.num_epochs):
        for iteration, img_lowlight in enumerate(train_loader):
            img_lowlight = img_lowlight.to(device)

            _, enhanced_image, A_maps = net(img_lowlight)

            loss_spa = torch.mean(L_spa(img_lowlight, enhanced_image))
            loss_col = 5 * torch.mean(L_color(enhanced_image))
            loss_exp = 10 * torch.mean(L_exp(enhanced_image))
            loss_tv = 200 * L_TV(A_maps)

            total_loss = loss_spa + loss_col + loss_exp + loss_tv

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip_norm)
            optimizer.step()

            if (iteration + 1) % args.display_iter == 0:
                print(f"Epoch {epoch} | Iteration {iteration+1} | Loss: {total_loss.item():.4f}")

        # Save snapshot at the end of every snapshot_iter epochs
        if epoch % args.snapshot_iter == 0 or epoch == args.num_epochs - 1:
            torch.save(net.state_dict(), os.path.join(args.snapshots_folder, f"Epoch{epoch}.pth"))
            print(f"Model saved: Epoch{epoch}.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default="../data/train_data/")
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--grad_clip_norm', type=float, default=0.1)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--display_iter', type=int, default=10)
    parser.add_argument('--snapshot_iter', type=int, default=10)
    parser.add_argument('--snapshots_folder', type=str, default="snapshots/")
    parser.add_argument('--load_pretrain', type=bool, default=False)
    parser.add_argument('--pretrain_dir', type=str, default="snapshots/Epoch99.pth")
    args = parser.parse_args()
    
    train(args)
