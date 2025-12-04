
from dataset import MammographyDataset
from model import ResNet
import torch
import torch.nn as nn
import os
import numpy as np

from torchvision import transforms
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix

import time
# GLOBALS
BATCH_SIZE = 40
EVAL_FREQUENCY = 5
MAX_EPOCHS = 100
USE_TOPOLOGY = False




import logging
logger = logging.getLogger('logger')
logger.setLevel(logging.DEBUG)

# index number of runs that have been done - set log name accordingly
run_number = 1
while True:
    if os.path.exists(f"logs/run_{run_number}.log"):
        run_number += 1
        continue
    else:
        break

fh = logging.FileHandler(f"logs/run_{run_number}.log")
fh.setLevel(logging.DEBUG)

sh = logging.StreamHandler()
sh.setLevel(logging.DEBUG)

formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

logger.addHandler(fh)
logger.addHandler(sh)


def main():
    logger.info("Performing data initialization and preprocessing")
    # Load datasets and perform preprocessing/transformations
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        # transforms.ToPILImage(),
        # transforms.Resize(re_size),
        transforms.Normalize(mean=0.5, std=0.5),
        # transforms.Resize(re_size),
        transforms.Resize((224, 224), antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.02, 0.02, 0.02, 0.01),
        transforms.RandomRotation([-180, 180]),
        transforms.RandomAffine([-180, 180], translate=[0.1, 0.1],
                                scale=[0.7, 1.3]),
        # transforms.RandomCrop(input_size),

    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        # transforms.ToPILImage(),
        transforms.Normalize(0.5, 0.5),
        transforms.Resize((224, 224), antialias=True),
        # transforms.ToTensor(),
    ])
    train_set = MammographyDataset(
        #img_path=data_path,
        transform=train_transform, train=True
    )
    val_set = MammographyDataset(
        #img_path=data_path,
        transform=val_transform, train=False
    )
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE,
                              shuffle=True, pin_memory=True,
                              num_workers=12,
                              sampler=None)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE,
                            shuffle=False, pin_memory=True,
                            num_workers=12,
                            sampler=None)
    logger.info("CBIS-DDSM Calc Dataset loaded successfully")


    # Set up environment and model
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    logger.info(f"The device is {device}")
    model = ResNet(num_classes=2, topo_layers=[True, True, True, False], use_topology=USE_TOPOLOGY)

    optimizer = torch.optim.SGD(model.parameters(), momentum=0.9)
    loss_pred_fn = nn.CrossEntropyLoss().to(device)
    loss_topo_fn = nn.CrossEntropyLoss().to(device)
    model.to(device)
    


    best_epoch = {"epoch": 0, "acc": -1.0}


    # Alpha is a hyperparameter in the original paper. Here we just assume it to be 1
    if USE_TOPOLOGY:
        alpha=1
    else:
        alpha=0
    epoch = 0
    while epoch < MAX_EPOCHS:
        logger.info(f"================= Epoch {epoch}/{MAX_EPOCHS} =================")
        start = time.time()
        train_losses = []



        logger.info("Beginning training phase")
        model.train()
        for batch_index, (data, target, pd) in enumerate(train_loader):
            logger.info(f"Training on batch #{batch_index}")
            #print(f"Shape of pd: {pd}")
            
            data = data.float().to(device)
            target = target.to(device)
            pd = pd.float().to(device)

            predict, topo = model(data,pd)

            # Check loss and optimize
            optimizer.zero_grad()
            pred_loss = loss_pred_fn(predict, target)
            topo_loss = loss_topo_fn(topo, target)
            total_loss = pred_loss + alpha * topo_loss
            total_loss.backward()
            optimizer.step()
            train_losses.append(total_loss.item())


        if epoch % EVAL_FREQUENCY ==0:
        #if epoch==0: - debug
            # Then we run evaluation
            logger.info("Performing evaluation step")
            with torch.no_grad():
                model.eval()

                y_true = []
                y_pred = []
                y_prob = []

                for _, (data,target,pd) in enumerate(val_loader):
                    data = data.float().to(device)
                    target = target.to(device)
                    pd = pd.float().to(device)

                    predict, topo = model(data,pd)


                    prob = torch.softmax(predict, dim=-1)
                    pred = torch.argmax(prob, dim=1).cpu().data.numpy()

                    y_prob.extend(prob.cpu().data.numpy())
                    y_pred.extend(pred)
                    target = target.cpu().data.numpy()
                    y_true.extend(target)

                
                y_prob = np.vstack(y_prob)
                acc = accuracy_score(y_true, y_pred)
                auc = roc_auc_score(y_true, y_prob[:, 1])
                cm = confusion_matrix(y_true, y_pred)

                #print(f"y_pred: {y_pred}")
                #print(f"y_true: {y_true}")

                if acc > best_epoch["acc"]:
                    best_epoch["epoch"] = epoch
                    best_epoch["acc"] = acc
                    best_epoch["auc"] = auc
                    best_epoch["cm"] = cm
        end = time.time()
        runtime = end - start
        logger.info(f"Epoch took {runtime} seconds")
        epoch+=1
    
    logger.info("================= Finished Training =================")
    logger.info(f"Best epoch: {best_epoch['epoch']}")
    logger.info(f"Accuracy: {round((best_epoch['acc'])*100, 2)}%")
    logger.info(f"AUC: {best_epoch['auc']}")
    logger.info(f"Confusion Matrix: {best_epoch['cm']}")
        


                    

if __name__=="__main__":
    main()