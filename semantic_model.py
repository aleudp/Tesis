import os
import argparse
import glob

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import torchvision.transforms as transforms


# ============================================================
# 1. Dataset simple para carpeta de imágenes 224x224
# ============================================================

class SimpleImageFolder(Dataset):
    """
    Carga TODAS las imágenes (jpg/png/jpeg) dentro de data_dir
    sin usar etiquetas. Asume que ya están preprocesadas a 224x224.
    """
    def __init__(self, root_dir):
        self.root_dir = root_dir
        exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
        self.files = []
        for e in exts:
            self.files.extend(glob.glob(os.path.join(root_dir, '**', e), recursive=True))
        if len(self.files) == 0:
            raise RuntimeError(f"No se encontraron imágenes en {root_dir}")
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),   # por si alguna se escapó
            transforms.ToTensor(),           # [0,1]
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img


# ============================================================
# 2. Bloque Squeeze-and-Excitation (Atención de canal)
# ============================================================

class SEBlock(nn.Module):
    """
    Bloque Squeeze-and-Excitation:
      - Squeeze: global average pooling por canal
      - Excitation: MLP pequeño que recalibra canales
    """
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        # Global Average Pooling: [B,C,H,W] -> [B,C]
        y = x.mean(dim=(2, 3))
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y)          # [B,C] entre 0 y 1
        y = y.view(b, c, 1, 1)       # re-escalar por canal
        return x * y


# ============================================================
# 3. Bloques de encoder/decoder con atención
# ============================================================

class ConvBlockSE(nn.Module):
    """
    Bloque conv + BN + ReLU + SE opcional.
    Puede incluir downsampling por stride=2.
    """
    def __init__(self, in_ch, out_ch, stride=1, use_se=True):
        super(ConvBlockSE, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3,
                              stride=stride, padding=1, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_ch, reduction=16)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        if self.use_se:
            x = self.se(x)
        return x


class DeconvBlockSE(nn.Module):
    """
    Bloque deconv (ConvTranspose2d) + BN + ReLU + SE opcional.
    Hace upsampling cuando stride=2.
    """
    def __init__(self, in_ch, out_ch, stride=2, use_se=True):
        super(DeconvBlockSE, self).__init__()
        self.deconv = nn.ConvTranspose2d(
            in_ch, out_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            output_padding=1 if stride == 2 else 0,
            bias=False
        )
        self.bn   = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_ch, reduction=16)

    def forward(self, x):
        x = self.deconv(x)
        x = self.bn(x)
        x = self.relu(x)
        if self.use_se:
            x = self.se(x)
        return x


# ============================================================
# 4. Autoencoder con atención (para 224x224)
# ============================================================

class SemanticAutoencoder(nn.Module):
    """
    Autoencoder convolucional para imágenes 224x224 RGB.
    Encoder:
      224x224 -> 112x112 -> 56x56 -> 28x28 -> 14x14 -> 7x7
    Con atención SE en cada bloque.
    Latent: vector de tamaño latent_dim.

    Decoder:
      latent_dim -> 512x7x7 -> ... -> 224x224
    """
    def __init__(self, latent_dim=128):
        super(SemanticAutoencoder, self).__init__()
        self.latent_dim = latent_dim

        # -------- Encoder --------
        # Etapa 1: 224x224 -> 112x112
        self.enc1 = ConvBlockSE(3,   64, stride=2, use_se=True)   # 112x112
        # Etapa 2: 112x112 -> 56x56
        self.enc2 = ConvBlockSE(64, 128, stride=2, use_se=True)   # 56x56
        # Etapa 3: 56x56 -> 28x28
        self.enc3 = ConvBlockSE(128, 256, stride=2, use_se=True)  # 28x28
        # Etapa 4: 28x28 -> 14x14
        self.enc4 = ConvBlockSE(256, 512, stride=2, use_se=True)  # 14x14
        # Etapa 5: 14x14 -> 7x7
        self.enc5 = ConvBlockSE(512, 512, stride=2, use_se=True)  # 7x7

        # Flatten 512 x 7 x 7
        self.flatten_dim = 512 * 7 * 7
        self.fc_enc = nn.Linear(self.flatten_dim, latent_dim)

        # -------- Decoder --------
        self.fc_dec = nn.Linear(latent_dim, self.flatten_dim)

        self.dec1 = DeconvBlockSE(512, 512, stride=2, use_se=True)  # 7 -> 14
        self.dec2 = DeconvBlockSE(512, 256, stride=2, use_se=True)  # 14 -> 28
        self.dec3 = DeconvBlockSE(256, 128, stride=2, use_se=True)  # 28 -> 56
        self.dec4 = DeconvBlockSE(128, 64,  stride=2, use_se=True)  # 56 -> 112
        self.dec5 = DeconvBlockSE(64,  32,  stride=2, use_se=True)  # 112 -> 224

        # Capa final para volver a 3 canales
        self.conv_out = nn.Conv2d(32, 3, kernel_size=3, padding=1)
        self.out_act  = nn.Sigmoid()  # salida [0,1]

    def encode(self, x):
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)
        x = self.enc4(x)
        x = self.enc5(x)
        x = x.view(x.size(0), -1)         # [B, 512*7*7]
        z = self.fc_enc(x)                # [B, latent_dim]
        return z

    def decode(self, z):
        x = self.fc_dec(z)                # [B, 512*7*7]
        x = x.view(-1, 512, 7, 7)
        x = self.dec1(x)
        x = self.dec2(x)
        x = self.dec3(x)
        x = self.dec4(x)
        x = self.dec5(x)
        x = self.conv_out(x)
        x = self.out_act(x)
        return x

    def forward(self, x):
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat


# ============================================================
# 5. Entrenamiento
# ============================================================

def train_model(latent_dim=128,
                epochs=20,
                lr=1e-3,
                batch_size=32,
                model_path='semantic_autoencoder_224_se.pth',
                data_dir='./ILSVRC2012_img_val_224'):

    print(f"Entrenando modelo SE con dim latente = {latent_dim}")
    print(f"Data dir: {data_dir}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    # Dataset + DataLoader
    dataset = SimpleImageFolder(data_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size,
                            shuffle=True, num_workers=4, pin_memory=True)

    # Modelo + optimizador + loss
    model = SemanticAutoencoder(latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # Bucle de entrenamiento
    for epoch in range(epochs):
        running_loss = 0.0
        model.train()

        for i, inputs in enumerate(dataloader):
            inputs = inputs.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, inputs)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if (i + 1) % 100 == 0:
                print(f"[{epoch+1}, {i+1:5d}] loss: {running_loss / 100:.4f}")
                running_loss = 0.0

        # Puedes guardar checkpoints por época si quieres
        # torch.save(model.state_dict(), model_path.replace('.pth', f'_ep{epoch+1}.pth'))

    print("Entrenamiento finalizado.")
    torch.save(model.state_dict(), model_path)
    print(f"Modelo guardado en: {model_path}")


# ============================================================
# 6. Funciones de inferencia (encode / decode)
# ============================================================

def encode_image(image_path, model_path, latent_vector_path, latent_dim=64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SemanticAutoencoder(latent_dim=latent_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        z = model.encode(image_tensor)   # [1, latent_dim]

    np.save(latent_vector_path, z.cpu().numpy())
    print(f"Vector latente guardado en {latent_vector_path}")


def decode_vector(latent_vector_path, model_path, output_image_path, latent_dim=64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SemanticAutoencoder(latent_dim=latent_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    z_np = np.load(latent_vector_path)
    z = torch.from_numpy(z_np).float().to(device)   # [1, latent_dim]

    with torch.no_grad():
        recon = model.decode(z)                     # [1,3,224,224]

    recon_img = transforms.ToPILImage()(recon.squeeze(0).cpu())
    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
    recon_img.save(output_image_path)
    print(f"Imagen reconstruida guardada en {output_image_path}")


# ============================================================
# 7. CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Autoencoder Semántico con atención SE para 224x224.')
    parser.add_argument('mode', choices=['train', 'encode', 'decode'],
                        help='Modo de operación: train / encode / decode.')

    parser.add_argument('--latent_dim', type=int, default=128,
                        help='Dimensión del espacio latente.')
    parser.add_argument('--model_path', type=str, default='semantic_autoencoder_224_se.pth',
                        help='Ruta al archivo .pth del modelo.')

    # Para train
    parser.add_argument('--data_dir', type=str, default='./ILSVRC2012_img_val_224',
                        help='Directorio con imágenes de entrenamiento (ya 224x224).')
    parser.add_argument('--epochs', type=int, default=20, help='Número de épocas de entrenamiento.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Tasa de aprendizaje.')
    parser.add_argument('--batch_size', type=int, default=32, help='Tamaño de batch.')

    # Para encode/decode
    parser.add_argument('--image_path', type=str,
                        help='Ruta a la imagen de entrada (para encode).')
    parser.add_argument('--vector_path', type=str, default='latent_vector.npy',
                        help='Ruta al archivo del vector latente (.npy).')
    parser.add_argument('--output_path', type=str, default='reconstructed_image.png',
                        help='Ruta a la imagen reconstruida (para decode).')

    args = parser.parse_args()

    if args.mode == 'train':
        train_model(latent_dim=args.latent_dim,
                    epochs=args.epochs,
                    lr=args.lr,
                    batch_size=args.batch_size,
                    model_path=args.model_path,
                    data_dir=args.data_dir)

    elif args.mode == 'encode':
        if not args.image_path:
            raise ValueError("Se requiere --image_path en modo encode.")
        os.makedirs(os.path.dirname(args.vector_path), exist_ok=True)
        encode_image(args.image_path, args.model_path,
                     args.vector_path, args.latent_dim)

    elif args.mode == 'decode':
        if not os.path.exists(args.vector_path):
            raise FileNotFoundError(f"No existe el vector latente: {args.vector_path}")
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        decode_vector(args.vector_path, args.model_path,
                      args.output_path, args.latent_dim)


if __name__ == '__main__':
    main()
