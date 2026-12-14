import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets

import os

def CVDB_CVPR(dataset_name='Urban100', mode='train', batch_size=1, shuffle=False, crop_size=(512, 512), resize=False):

    if os.path.exists('../dataset/'+dataset_name+'/'):
        imgs_path = '../dataset/'+dataset_name+'/' 
    else: 
        imgs_path = './dataset/'+dataset_name+'/' 
    
    if resize: 
        transform_data = transforms.Compose([transforms.CenterCrop(crop_size), transforms.Resize(int(crop_size[0]/2)), transforms.ToTensor()]) 
    
    else: 
        transform_data = transforms.Compose([transforms.CenterCrop(crop_size), transforms.ToTensor()]) 
        
    if mode == 'train': 
        imgs_path = imgs_path + 'train/' 
    if mode == 'test': 
        imgs_path = imgs_path + 'test/' 
    if mode == 'val': 
        imgs_path = imgs_path + 'val/'
    
    dataset = datasets.ImageFolder(imgs_path, transform=transform_data, target_transform=None) 
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers = 12, shuffle=shuffle, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    
    return dataloader
