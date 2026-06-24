"""
Standalone GPU diagnostic for SNN training collapse.
Run with: python3 diagnose_gpu.py
No framework imports — pure PyTorch + snnTorch.
"""
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

import snntorch as snn
from snntorch import surrogate
print(f"snnTorch version: {snn.__version__}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# -----------------------------------------------------------------------
# 1. Test 1: Does a simple SNN train on CIFAR-10 (10 classes, easy)?
# -----------------------------------------------------------------------
print("=" * 60)
print("TEST 1: Minimal SNN on CIFAR-10 (should reach >30% by epoch 5)")
print("=" * 60)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                         transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True,
                                           num_workers=2, drop_last=True)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                        transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=256, shuffle=False, num_workers=2)

T = 4
beta = 0.9
threshold = 0.5
spike_grad = surrogate.fast_sigmoid(slope=25)

class MinimalSNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(64)
        self.lif1  = snn.Leaky(beta=beta, threshold=threshold,
                                spike_grad=spike_grad, init_hidden=False)
        self.pool1 = nn.AvgPool2d(2)

        self.conv2 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(128)
        self.lif2  = snn.Leaky(beta=beta, threshold=threshold,
                                spike_grad=spike_grad, init_hidden=False)
        self.pool2 = nn.AvgPool2d(2)

        self.conv3 = nn.Conv2d(128, 256, 3, padding=1, bias=False)
        self.bn3   = nn.BatchNorm2d(256)
        self.lif3  = snn.Leaky(beta=beta, threshold=threshold,
                                spike_grad=spike_grad, init_hidden=False)
        self.pool3 = nn.AvgPool2d(2)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc  = nn.Linear(256, 10)

    def forward(self, x):
        m1 = self.lif1.init_leaky()
        m2 = self.lif2.init_leaky()
        m3 = self.lif3.init_leaky()
        out = 0
        for t in range(T):
            h = self.pool1(self.lif1(self.bn1(self.conv1(x)), m1)[0])
            m1 = self.lif1(self.bn1(self.conv1(x)), self.lif1.init_leaky())[1]  # recompute
            # Simpler: just use stateless forward
            s1, m1 = self.lif1(self.bn1(self.conv1(x)), m1)
            h = self.pool1(s1)
            s2, m2 = self.lif2(self.bn2(self.conv2(h)), m2)
            h = self.pool2(s2)
            s3, m3 = self.lif3(self.bn3(self.conv3(h)), m3)
            h = self.gap(s3).flatten(1)
            out = out + self.fc(h)
        return out / T

# Actually write it cleanly
class CleanMinimalSNN(nn.Module):
    def __init__(self, num_classes=10, T=4):
        super().__init__()
        self.T = T
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1, bias=False)
        self.bn3   = nn.BatchNorm2d(256)
        self.gap   = nn.AdaptiveAvgPool2d(1)
        self.fc    = nn.Linear(256, num_classes)
        self.pool  = nn.AvgPool2d(2)

        self.lif1 = snn.Leaky(beta=beta, threshold=threshold,
                               spike_grad=spike_grad, init_hidden=False)
        self.lif2 = snn.Leaky(beta=beta, threshold=threshold,
                               spike_grad=spike_grad, init_hidden=False)
        self.lif3 = snn.Leaky(beta=beta, threshold=threshold,
                               spike_grad=spike_grad, init_hidden=False)

    def forward(self, x):
        m1 = self.lif1.init_leaky()
        m2 = self.lif2.init_leaky()
        m3 = self.lif3.init_leaky()
        out = torch.zeros(x.size(0), self.fc.out_features, device=x.device)
        for _ in range(self.T):
            s1, m1 = self.lif1(self.bn1(self.conv1(x)), m1)
            s1 = self.pool(s1)
            s2, m2 = self.lif2(self.bn2(self.conv2(s1)), m2)
            s2 = self.pool(s2)
            s3, m3 = self.lif3(self.bn3(self.conv3(s2)), m3)
            s3 = self.pool(s3)
            out = out + self.fc(self.gap(s3).flatten(1))
        return out / self.T

model = CleanMinimalSNN(num_classes=10, T=T).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model params: {n_params/1e6:.2f}M")

optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
criterion = nn.CrossEntropyLoss()

for epoch in range(10):
    model.train()
    correct = total = 0
    for x, y in trainloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        correct += logits.argmax(1).eq(y).sum().item()
        total += y.size(0)

    model.eval()
    c2 = t2 = 0
    with torch.no_grad():
        for x, y in testloader:
            x, y = x.to(device), y.to(device)
            c2 += model(x).argmax(1).eq(y).sum().item()
            t2 += y.size(0)
    print(f"  Epoch {epoch+1}: train={correct/total:.4f} test={c2/t2:.4f}")

print()

# -----------------------------------------------------------------------
# 2. Test 2: Is the LIF membrane state persisting across batches?
#    (A common GPU bug: if init_leaky() returns a stale tensor instead
#    of zeros, the SNN accumulates state across batches and saturates.)
# -----------------------------------------------------------------------
print("=" * 60)
print("TEST 2: LIF init_leaky() freshness check")
print("=" * 60)

lif_test = snn.Leaky(beta=0.9, threshold=0.5, init_hidden=False).to(device)

# Run two separate "batches" — mem should reset between them
x1 = torch.ones(4, 10, device=device) * 2.0   # strong input, should spike immediately
m = lif_test.init_leaky()
spikes_batch1 = []
for t in range(4):
    spk, m = lif_test(x1, m)
    spikes_batch1.append(spk.mean().item())

# Reinit mem — this is what our code does at each forward()
m2 = lif_test.init_leaky()
x2 = torch.zeros(4, 10, device=device)   # zero input — should NOT spike
spikes_batch2 = []
for t in range(4):
    spk, m2 = lif_test(x2, m2)
    spikes_batch2.append(spk.mean().item())

print(f"  Batch 1 (strong input) spike rates: {spikes_batch1}")
print(f"  Batch 2 (zero input, fresh mem) spike rates: {spikes_batch2}")
print(f"  Batch 2 should be all zeros: {all(s == 0.0 for s in spikes_batch2)}")

# -----------------------------------------------------------------------
# 3. Test 3: Does AutoAugment work on your system?
#    (Some environments have broken AutoAugment that corrupts inputs.)
# -----------------------------------------------------------------------
print()
print("=" * 60)
print("TEST 3: AutoAugment sanity check")
print("=" * 60)

try:
    aa_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    aa_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=False,
                                           transform=aa_transform)
    loader = torch.utils.data.DataLoader(aa_set, batch_size=32, shuffle=True)
    x, y = next(iter(loader))
    print(f"  AutoAugment output: shape={tuple(x.shape)} "
          f"min={x.min():.3f} max={x.max():.3f} nan={x.isnan().any().item()}")
    print(f"  AutoAugment: {'OK' if not x.isnan().any() else 'PRODUCES NaN — THIS IS THE BUG'}")
except Exception as e:
    print(f"  AutoAugment FAILED: {e}")

# -----------------------------------------------------------------------
# 4. Test 4: Gradient flow through 10-layer spiking network on GPU
# -----------------------------------------------------------------------
print()
print("=" * 60)
print("TEST 4: Gradient flow through 10-layer SNN on GPU")
print("=" * 60)

class DeepSNN(nn.Module):
    def __init__(self, depth=10):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, bias=False),
                          nn.BatchNorm2d(64))
            for _ in range(depth)
        ])
        self.lifs = nn.ModuleList([
            snn.Leaky(beta=0.9, threshold=0.5, spike_grad=surrogate.fast_sigmoid(25),
                      init_hidden=False)
            for _ in range(depth)
        ])
        self.stem = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        mems = [l.init_leaky() for l in self.lifs]
        out = torch.zeros(x.size(0), 10, device=x.device)
        for _ in range(4):
            h = self.stem(x)
            for i, (conv, lif) in enumerate(zip(self.convs, self.lifs)):
                h, mems[i] = lif(conv(h), mems[i])
            out = out + self.fc(self.gap(h).flatten(1))
        return out / 4

deep = DeepSNN(depth=10).to(device)
x = torch.randn(8, 3, 32, 32, device=device)
y = torch.randint(0, 10, (8,), device=device)

deep.zero_grad()
loss = nn.CrossEntropyLoss()(deep(x), y)
loss.backward()

grad_norms = []
for name, p in deep.named_parameters():
    if p.grad is not None and 'conv' in name:
        grad_norms.append((name, p.grad.norm().item()))

print(f"  Loss: {loss.item():.4f}")
print(f"  Gradient norms per conv layer:")
for name, gn in grad_norms[:5]:
    print(f"    {name}: {gn:.6f}")
any_zero = any(gn < 1e-8 for _, gn in grad_norms)
print(f"  Any effectively-zero gradients: {any_zero}")
if any_zero:
    print("  WARNING: Some gradients are zero — dead neuron / vanishing gradient confirmed")
else:
    print("  Gradient flow: OK")

print("\nDiagnostic complete.")
