from architecture import restore_model, get_model
from torchvision import datasets, transforms
from PIL import Image

import torch
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn

# Load the model and test dataset

def data_process(batch_size=64):
    """
    Preprocess the dataset
    Args:
        batch_size (int): number of each mini batch.
    Returns:
        dataloader (torch DataLoader): the data loader for test dataset
    """
    data_transforms =  transforms.Compose([
    transforms.Resize(size = (224,224)),
    transforms.ToTensor(),
    ])
                                 
    image_datasets = datasets.ImageFolder("../data", data_transforms) 


    dataloader = torch.utils.data.DataLoader(image_datasets, batch_size=batch_size,
                                              shuffle=False)
    
    dataset_size = len(image_datasets) 
    class_names = image_datasets.classes
    
    print("All class names from 0 to 9: ", class_names)
    print("Size of dataset: ", dataset_size)
    return dataloader

def plot_sample(X, M, N):
    """
    Plot a subset of a dataset given the tensor of the feature vectors and labels.
    """
    
    #%matplotlib inline

    print("Show the images...")
    f,ax = plt.subplots(M, N, sharex=True, sharey=True, figsize=(N*3, M*3))
    for i in range(M):
        for j in range(N):
            ax[i][j].imshow(X[i*N+j].cpu().detach().numpy().transpose((1, 2, 0)))
            ax[i][j].set_axis_off()
    plt.tight_layout()
    plt.show();

def load_eyeglass_mask():
    """
    Load the mask for eyeglass frame attack. 
    Returns:
        mask (torch.tensor): the mask. Size: 3*224*224.
    """
    
    mask = np.array(Image.open("eyeglass_mask.png"))/255. # Read the image, the format is channel last
    mask = np.moveaxis(mask, 2, 0) # Channel last to channel first (default format in pytorch)
    mask = torch.from_numpy(mask).float() # From numpy to torch.tensor
    return mask

''' ==================== '''
''' Your solutions below '''
''' ==================== '''

''' Problem 1 '''

def evaluate_clean(model, test_loader):
    """
    Evaluate the accuracy on data returned by test_loader.
    Args:
        model (torch model): the classification model.
        test_loader (DataLoader): the dataloader for test data.
    Returns:
        accuracy (float or one-element tensor): percentage of correctly classified samples in test loader.
    """
    model.eval() # set the model to evaluation mode
    accuracy = 0

    with torch.no_grad(): 
        for X, y in test_loader:
            X = X[:,[2,1,0],:,:] # RGB to BGR (very important)
            y_pred = model(X) # run model on the batch of images to get a score for each class
            accuracy += (y_pred.argmax(dim=1) == y).sum().item() # count the number of correctly classified samples in this batch
    accuracy = 100 * accuracy / len(test_loader.dataset) # compute the overall accuracy after looking at all batches

    return accuracy

''' Problem 2 '''

def eyeglass_batch(model, X, y, mask, epsilon, alpha, num_steps):
    """
    Produce perturbations of eyeglass frame attack for a given mini-batch of input (X, y) and mask.
    Args:
        model (torch model): the classification model.
        X (torch.tensor): the mini-batch of images. Dimension: batch_size*3*224*224.
        y (torch.tensor): the trues label of X.
        mask (torch.tensor): the mask. Dimension: 3*224*224.
        epsilon (float): the limit on the perturbation. Pixel values of perturbation 
                         should be in the interval (-epsilon, epsilon). 
        alpha (float): the stepsize.
        num_steps (int): number of steps.
    Returns:
        delta.detach() (torch.tensor): the detach() method of the perturbation delta.
    """
    
    # Initialize the perturbation delta to have zeros as its elements.
    # delta should have the same size with X.
    model.eval()
    delta = torch.zeros_like(X, requires_grad=True)
    
    for i in range(num_steps):
        # Compute the loss with the current perturbation
        loss = torch.nn.CrossEntropyLoss()(model(X + delta), y) # compute the cross-entropy loss between the model's predictions and the true labels
        loss.backward() # backwards propogate the loss to compute the gradient with respect to the perturbation delta

        # update the perturbation
        delta.data += alpha * delta.grad.sign() * mask

        # clip the perturbation to stay within the epsilon limit
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)

        # make sure the perturbation keeps X+delta within the [0,1] range
        delta.data = torch.clamp(delta.data, -X, 1-X)
        delta.grad.zero_() # zero out the gradient for the next iteration
    
    
    # Note that delta should be clipped such that X+delta lies in the [0,1] range.
    # That is, delta should lies in the [-X, 1-X] range. Note that this is a separate requirement from
    # the limit on the perturbation set by epsilon.
    return delta.detach()

def evaluate_eyeglass(model, test_loader, eyeglass_mask, epsilon=1.0, alpha=0.2, num_steps=10):
    """
    Evaluate the eyeglass frame attack on data returned by test_loader.
    Args:
        model (torch model): the classification model.
        test_loader(Data Loader): the dataloader for test data.
        mask (torch.tensor): the mask. Dimension: 3*224*224.
        epsilon (float): the limit on the perturbation. Pixel values of perturbation 
                         should be in the interval (-epsilon, epsilon). 
        alpha (float): the stepsize.
        num_steps (int): number of steps.
    Returns:
        X_adv (torch.tensor): the tensor of the adversarial examples of test data. Size:30*3*224*224.
        accuracy (float or one-element tensor): the accuracy of model on adversarial examples.
    """
    accuracy = 0
    X_adv_list = []
    for batch_idx, (X, y) in enumerate(test_loader):
        X = X[:,[2,1,0],:,:]
        delta = eyeglass_batch(model, X, y, eyeglass_mask, epsilon, alpha, num_steps)
        
        X_adv = X + delta # apply the perturbation to the original input to create the adversarial example
        X_adv_list.append(X_adv)
        accuracy += (model(X_adv).argmax(dim=1) == y).sum().item() # accumulate the number of correct predictions for this batch
    accuracy = 100 * accuracy / len(test_loader.dataset) # compute the overall accuracy after looking at all batches
    return torch.cat(X_adv_list, dim=0), accuracy # return the concatenated adversarial examples and the overall accuracy

''' Problem 3 '''

def occlusion_mask(idx):
    """
    Return the mask used for occlusion attack based on the index.
    idx = 0: upper left corner
    idx = 1: upper right corner
    idx = 2: lower left corner
    idx = 3: lower right corner
    idx = 4: center
    The occlusion region should have 70*70 pixels.
    Args:
        idx (int): index of the mask.
    returns:
        mask (torch.tensor): occlusion mask based on the index. Size: 3*224*224.
    """
    mask = torch.zeros((3, 224, 224))
    if idx == 0:
        mask[:, :70, :70] = 1 #upper left corner
    elif idx == 1:
        mask[:, :70, -70:] = 1 #upper right corner
    elif idx == 2:
        mask[:, -70:, :70] = 1 #lower left corner
    elif idx == 3:
        mask[:, -70:, -70:] = 1 #lower right corner
    elif idx == 4:
        mask[:, 77:147, 77:147] = 1 #center
    
    return mask

def occlusion_batch(model, X, y, epsilon, alpha, num_steps):
    """
    Produce perturbations of occlusion attack for a given mini-batch of input (X, y).
    The mask that results in the maximum loss among the 5 options is selected.
    Args:
        model (torch model): the classification model.
        X (torch.tensor): the mini-batch of images. Dimension: batch_size*3*224*224.
        y (torch.tensor): the trues label of X.
        epsilon (float): the limit on the perturbation. Pixel values of perturbation 
                         should be in the interval (-epsilon, epsilon). 
        alpha (float): the stepsize.
        num_steps (int): number of steps.
    Returns:
        max_delta (torch.tensor): the perturbation that has the max loss compared to those using different masks.    
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction='none')

    max_loss = torch.full((X.shape[0],), -float('inf'))
    max_delta = torch.zeros_like(X)
    
    # Note that delta should be clipped such that X+delta lies in the [0,1] range.
    # That is, delta should lies in the [-X, 1-X] range. Note that this is a separate requirement from
    # the limit on the perturbation set by epsilon.

    for i in range(5):
        mask = occlusion_mask(i) #make occulation mask for current iteration
        delta = torch.zeros_like(X, requires_grad=True) # initialize the perturbation to zero
        # Produce perturbations based on the mask, just like you did in the eyeglass_batch
        # You should select the optimal perturbation once all the five adversarial examples are produced 
        
        # When you use nn.CrossEntropyLoss to determine the max delta, 
        # be careful with the reduction parameter - you want to set reduction='none'
        # to avoid reducing the output into a single value for the minibatch
        # ***after you finish training the attack***
           # Compute the loss with the current perturbation

        for _ in range(num_steps):
            loss = nn.CrossEntropyLoss()(model(X + delta), y) # compute the cross-entropy loss between the model's predictions and the true labels
            loss.backward() # backwards propogate the loss to compute the gradient with respect to the perturbation delta
            delta.data += alpha * delta.grad.sign() * mask  # update the perturbation
            delta.data = torch.clamp(delta.data, -epsilon, epsilon) # clip the perturbation to stay within the epsilon limit
            delta.data = torch.clamp(delta.data, -X, 1-X) # make sure the perturbation keeps X+delta within the [0,1] range
            delta.grad.zero_() # zero out the gradient for the next iteration

        with torch.no_grad(): # compute the total loss without tracking gradients
            total_loss = criterion(model(X + delta), y) # compute the total loss for the current perturbation
        better = total_loss > max_loss # figure out which ones have a higher loss than the current max loss
        max_loss[better] = total_loss[better] # update the max loss for the samples that have a higher loss
        max_delta[better] = delta.detach()[better] # update  max delta 
        
    return max_delta

def evaluate_occlusion(model, test_loader, epsilon=1.0, alpha=0.2, num_steps=10):
    """
    Evaluate the occlusion attack on data returned by test_loader.
    Args:
        model (torch model): the classification model.
        test_loader(Data Loader): the dataloader for test data.
        epsilon (float): the limit on the perturbation. Pixel values of perturbation 
                         should be in the interval (-epsilon, epsilon). 
        alpha (float): the stepsize.
        num_steps (int): number of steps.
    Returns:
        X_adv (torch.tensor): the tensor of the adversarial examples of test data. Size:30*3*224*224.
        accuracy (float or one-element tensor): the accuracy of model on adversarial examples.
    """
    accuracy = 0.0
    X_adv_list = []
    for batch_idx, (X, y) in enumerate(test_loader):
        X = X[:,[2,1,0],:,:]
        delta = occlusion_batch(model, X, y, epsilon, alpha, num_steps)
        X_adv = X + delta
        X_adv_list.append(X_adv)
        with torch.no_grad():
            accuracy += (model(X_adv).argmax(dim=1) == y).sum().item()
    accuracy = 100 * accuracy / len(test_loader.dataset)
    return torch.cat(X_adv_list, dim=0), accuracy
