import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

import time
import copy
import os
import logging

import numpy as np
import matplotlib
matplotlib.use('Agg')  # <- Necessário para servidor sem display
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import timm
import pandas as pd

# ─────────────────────────────────────────
# Configurações
# ─────────────────────────────────────────
    
data_dir = 'train-curat-dataset'

model_name      = "vit_base_patch16_224"
num_classes     = 7
batch_size      = 16
num_epochs      = 200
feature_extract = False

CHECKPOINT_PATH = 'checkpoint_best.pth'
WEIGHTS_PATH    = 'nn-vt-org-weights.pth'
RESULTS_DIR     = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)



# ─────────────────────────────────────────
# Logger
# ─────────────────────────────────────────
log_path = os.path.join(RESULTS_DIR, 'training_log.txt')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(log_path, mode='a'),
        logging.StreamHandler()
    ])
log = logging.getLogger()


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
log.info(f"Usando dispositivo: {device}")

if torch.cuda.is_available():
    log.info(f"VRAM usada: {torch.cuda.memory_allocated()/1024**2:.1f} MB")
    log.info(f"VRAM total: {torch.cuda.get_device_properties(0).total_memory/1024**2:.1f} MB")
# ─────────────────────────────────────────
# Transformações
# ─────────────────────────────────────────
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'test': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# ─────────────────────────────────────────
# Datasets e Dataloaders
# ─────────────────────────────────────────
image_datasets = {
    x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
    for x in ['train', 'val', 'test']
}
dataloaders = {
    x: torch.utils.data.DataLoader(
        image_datasets[x], batch_size=batch_size, shuffle=True, num_workers=4
    )
    for x in ['train', 'val', 'test']
}
dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val', 'test']}
class_names   = image_datasets['train'].classes

# ─────────────────────────────────────────
# Inicializar modelo
# ─────────────────────────────────────────
def initialize_model(model_name, num_classes, feature_extract, use_pretrained=True):
    if model_name == "vit_base_patch16_224":
        model_ft = timm.create_model(
            'vit_base_patch16_224', pretrained=use_pretrained, num_classes=num_classes
        )
    else:
        log.info("Invalid model name, exiting...")
        exit()
    return model_ft

model_ft = initialize_model(model_name, num_classes, feature_extract, use_pretrained=True)
model_ft = model_ft.to(device)

# ─────────────────────────────────────────
# Parâmetros e otimizador
# ─────────────────────────────────────────
def set_parameter_requires_grad(model, feature_extracting):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False

set_parameter_requires_grad(model_ft, feature_extract)

params_to_update = model_ft.parameters()
if feature_extract:
    params_to_update = [
        param for _, param in model_ft.named_parameters() if param.requires_grad
    ]

optimizer_ft = optim.SGD(params_to_update, lr=0.001, momentum=0.9)
criterion    = nn.CrossEntropyLoss()

# ─────────────────────────────────────────
# Retomar checkpoint se existir
# ─────────────────────────────────────────
start_epoch = 0
best_acc    = 0.0

train_acc_hist  = []
val_acc_hist    = []
train_loss_hist = []
val_loss_hist   = []

if os.path.exists(CHECKPOINT_PATH):
    log.info(f"[Checkpoint] Retomando de '{CHECKPOINT_PATH}'...")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model_ft.load_state_dict(checkpoint['model_state_dict'])
    optimizer_ft.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch     = checkpoint['epoch'] + 1
    best_acc        = checkpoint['best_acc']
    train_acc_hist  = checkpoint.get('train_acc_hist', [])
    val_acc_hist    = checkpoint.get('val_acc_hist', [])
    train_loss_hist = checkpoint.get('train_loss_hist', [])
    val_loss_hist   = checkpoint.get('val_loss_hist', [])
    log.info(f"[Checkpoint] Época inicial: {start_epoch} | Melhor val acc: {best_acc:.4f}")
else:
    log.info("[Checkpoint] Nenhum checkpoint encontrado. Iniciando do zero.")

# ─────────────────────────────────────────
# Treinamento
# ─────────────────────────────────────────
def train_model(model, dataloaders, criterion, optimizer, num_epochs,
                start_epoch, best_acc, train_acc_hist, val_acc_hist,
                train_loss_hist, val_loss_hist):
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(start_epoch, num_epochs):
        epoch_start = time.time()
        log.info(f'\nÉpoca {epoch}/{num_epochs - 1}')
        log.info('-' * 30)

        for phase in ['train', 'val']:
            model.train() if phase == 'train' else model.eval()

            running_loss     = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    loss    = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss     += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc  = running_corrects.double() / dataset_sizes[phase]

            log.info(f'  {phase:5s} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}')
            
            if phase == 'val':
                val_acc_hist.append(epoch_acc.item())
                val_loss_hist.append(epoch_loss)

                # Salva checkpoint a cada melhora
                if epoch_acc > best_acc:
                    best_acc       = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())

                    torch.save({
                        'epoch':               epoch,
                        'model_state_dict':    model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_acc':            best_acc,
                        'train_acc_hist':      train_acc_hist,
                        'val_acc_hist':        val_acc_hist,
                        'train_loss_hist':     train_loss_hist,
                        'val_loss_hist':       val_loss_hist,
                    }, CHECKPOINT_PATH)
                    log.info(f'  [Checkpoint] Salvo na época {epoch} | Val Acc: {best_acc:.4f}')

            else:  # train
                train_acc_hist.append(epoch_acc.item())
                train_loss_hist.append(epoch_loss)
        epoch_time = time.time() - epoch_start
        log.info(f"  Tempo da época: {epoch_time/60:.1f} min")

    time_elapsed = time.time() - since
    log.info(f'\nTreinamento concluído em {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    log.info(f'Melhor Val Acc: {best_acc:.4f}')

    model.load_state_dict(best_model_wts)
    return model, train_acc_hist, val_acc_hist, train_loss_hist, val_loss_hist


model_ft, train_acc_hist, val_acc_hist, train_loss_hist, val_loss_hist = train_model(
    model_ft, dataloaders, criterion, optimizer_ft,
    num_epochs=num_epochs,
    start_epoch=start_epoch,
    best_acc=best_acc,
    train_acc_hist=train_acc_hist,
    val_acc_hist=val_acc_hist,
    train_loss_hist=train_loss_hist,
    val_loss_hist=val_loss_hist,
)

# Salva pesos finais
torch.save(model_ft.state_dict(), WEIGHTS_PATH)
log.info(f'\n[Pesos] Salvos em: {WEIGHTS_PATH}')

# ─────────────────────────────────────────
# Plot: Accuracy e Loss → salvo em arquivo
# ─────────────────────────────────────────
def plot_training_history(train_acc, val_acc, train_loss, val_loss, save_path):
    epochs = range(1, len(train_acc) + 1)

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_acc,  label='Train Accuracy')
    plt.plot(epochs, val_acc,    label='Val Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_loss, label='Train Loss')
    plt.plot(epochs, val_loss,   label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    log.info(f'[Plot] Curvas de treino salvas em: {save_path}')

plot_training_history(
    train_acc_hist, val_acc_hist,
    train_loss_hist, val_loss_hist,
    save_path=os.path.join(RESULTS_DIR, 'training_curves.png')
)

# ─────────────────────────────────────────
# Avaliação no conjunto de teste
# ─────────────────────────────────────────
model_ft.eval()
test_corrects = 0
all_preds  = []
all_labels = []

with torch.no_grad():
    for inputs, labels in dataloaders['test']:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs      = model_ft(inputs)
        _, preds     = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        test_corrects += torch.sum(preds == labels.data)

test_acc = test_corrects.double() / dataset_sizes['test']
log.info(f'\n[Teste] Acurácia: {test_acc:.4f}')

# ─────────────────────────────────────────
# Confusion Matrix + Classification Report
# ─────────────────────────────────────────
conf_mat      = confusion_matrix(all_labels, all_preds)
class_report  = classification_report(all_labels, all_preds, target_names=class_names)

log.info(f"\nConfusion Matrix:\n{conf_mat}")
log.info(f"\nClassification Report:\n{class_report}")   

# Salva confusion matrix como imagem
plt.figure(figsize=(10, 8))
sns.heatmap(conf_mat, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')
plt.tight_layout()
cm_path = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
plt.savefig(cm_path)
plt.close()
log.info(f'[Plot] Confusion matrix salva em: {cm_path}')

# Salva classification report em .txt
report_path = os.path.join(RESULTS_DIR, 'classification_report.txt')
with open(report_path, 'w') as f:
    f.write(f"Test Accuracy: {test_acc:.4f}\n\n")
    f.write(f"Classification Report:\n{class_report}\n")
log.info(f'[Report] Classification report salvo em: {report_path}')

# ─────────────────────────────────────────
# DataFrame de resultados → CSV
# ─────────────────────────────────────────
actual_names    = [class_names[t] for t in all_labels]
predicted_names = [class_names[p] for p in all_preds]

res = pd.DataFrame({"actual": actual_names, "predicted": predicted_names})
csv_path = os.path.join(RESULTS_DIR, 'cura_vt_results.csv')
res.to_csv(csv_path, index=False)
log.info(f'[CSV] Resultados salvos em: {csv_path}')

# ─────────────────────────────────────────
# Métricas finais
# ─────────────────────────────────────────
y_true = np.array(all_labels)
y_pred = np.array(all_preds)

accuracy      = np.mean(y_true == y_pred)
precision     = np.diag(conf_mat) / np.sum(conf_mat, axis=0)
recall        = np.diag(conf_mat) / np.sum(conf_mat, axis=1)
f1_score      = 2 * precision * recall / (precision + recall)
avg_precision = np.nanmean(precision)
avg_recall    = np.nanmean(recall)
avg_f1_score  = np.nanmean(f1_score)

log.info(f"\nAccuracy:          {accuracy:.4f}")
log.info(f"Avg Precision:     {avg_precision:.4f}")
log.info(f"Avg Recall:        {avg_recall:.4f}")
log.info(f"Avg F1-Score:      {avg_f1_score:.4f}")

# Salva métricas em arquivo de texto também
metrics_path = os.path.join(RESULTS_DIR, 'metrics_summary.txt')
with open(metrics_path, 'w') as f:
    f.write(f"Accuracy:      {accuracy:.4f}\n")
    f.write(f"Avg Precision: {avg_precision:.4f}\n")
    f.write(f"Avg Recall:    {avg_recall:.4f}\n")
    f.write(f"Avg F1-Score:  {avg_f1_score:.4f}\n")
log.info(f'[Métricas] Salvas em: {metrics_path}')

log.info('\n✅ Tudo concluído. Arquivos salvos na pasta results/')