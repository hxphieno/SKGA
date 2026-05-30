import os
import json
import argparse
import logging
import torch
import numpy as np
import random
from torchvision import transforms
from torch.utils.data import DataLoader
from modules.dataset_with_structure import MREProcessor, MNRE_MI_Dataset_With_Structure
from modules.trainer_with_structure import RETrainerWithStructure
from models.BertModelsWithStructure import GLRAWithStructure

logging.basicConfig(format = '%(asctime)s - %(levelname)s -   %(message)s',
                    datefmt = '%m/cd/%Y %H:%M:%S',
                    level = logging.INFO)


def set_seed(seed=42):
    """set random seed"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    np.random.seed(seed)
    random.seed(seed)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_path',
                        type=str,
                        default='./dataset')
    parser.add_argument('--image_path',
                        type=str,
                        default='./dataset/images')
    parser.add_argument('--aux_image_path',
                        type=str,
                        default='./dataset/images_vg')
    parser.add_argument('--aux_image_dict',
                        type=str,
                        default='./dataset/images_vg.pth')
    parser.add_argument('--text_model_name',
                        type=str,
                        default='../pre_models/bert-base-uncased')
    parser.add_argument('--image_model_name',
                        type=str,
                        default='../pre_models/ViTL-32')
    parser.add_argument('--num_epochs',
                        default=20,
                        type=int,
                        help="num training epochs")
    parser.add_argument('--device',
                        default='cuda',
                        type=str,
                        help="cuda or cpu")
    parser.add_argument('--batch_size',
                        default=32,
                        type=int,
                        help="batch size")
    parser.add_argument('--lr',
                        default=2e-5,
                        type=float,
                        help="learning rate")
    parser.add_argument('--warmup_ratio',
                        default=0.1,
                        type=float)
    parser.add_argument('--seed',
                        default=42,
                        type=int,
                        help="random seed, default is 1")
    parser.add_argument('--max_seq_length',
                        default=128,
                        type=int)
    parser.add_argument('--structural_emb_dir',
                        type=str,
                        default='./structAlign/structural_embeddings',
                        help="directory containing structural embeddings")
    parser.add_argument('--structural_embedding_dim',
                        default=64,
                        type=int,
                        help="dimensionality of structural embeddings")
    parser.add_argument('--kg_dict_path',
                        type=str,
                        default='./KG/kg_dict.json',
                        help="path to KG dictionary")
    parser.add_argument('--kg_embedding_dim',
                        default=300,
                        type=int,
                        help="dimensionality of KG embeddings (Numberbatch is 300)")

    args = parser.parse_args()
    
    # Convert model paths to absolute paths to avoid HuggingFace Hub validation errors
    if os.path.exists(args.text_model_name):
        args.text_model_name = os.path.abspath(args.text_model_name)
    if os.path.exists(args.image_model_name):
        args.image_model_name = os.path.abspath(args.image_model_name)
    
    fileHandler = logging.FileHandler(f'./logs/result_with_structure.log', mode='a', encoding='utf8')
    file_format = logging.Formatter('%(asctime)s - %(levelname)s -   %(message)s')
    fileHandler.setFormatter(file_format)
    logger = logging.getLogger(__name__)
    logger.addHandler(fileHandler)
    for k,v in vars(args).items():
        logger.info(" " + str(k) +" = %s", str(v))

    def collate_fn(batch):
        # Use zip(*) to undo the batch list of tuples into separate tuples for each field
        input_ids, token_type_ids, attention_mask, main_images, aux_images, labels, image_ids, head_names, tail_names = zip(*batch)
        
        # Stack tensor fields; keep lists/tuples for metadata
        return torch.stack(input_ids), \
               torch.stack(token_type_ids), \
               torch.stack(attention_mask), \
               torch.stack(main_images), \
               torch.stack(aux_images), \
               torch.stack(labels), \
               image_ids, \
               head_names, \
               tail_names

    set_seed(args.seed)
    
    processor = MREProcessor(args)
    train_dataset = MNRE_MI_Dataset_With_Structure(processor, args, f'train.txt', is_train=True)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                                 num_workers=4, pin_memory=True, collate_fn=collate_fn)
    
    dev_dataset = MNRE_MI_Dataset_With_Structure(processor, args, f'val.txt')
    dev_dataloader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False, 
                               num_workers=4, pin_memory=True, collate_fn=collate_fn)
    
    test_dataset = MNRE_MI_Dataset_With_Structure(processor, args, f'test.txt')
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, 
                                num_workers=4, pin_memory=True, collate_fn=collate_fn) 

    re_dict = processor.get_relation_dict()
    num_labels = len(re_dict)
    
    # Load KG dict if exists
    kg_dict = None
    if args.kg_dict_path and os.path.exists(args.kg_dict_path):
        logger.info(f"Loading KG dict from {args.kg_dict_path}")
        with open(args.kg_dict_path, 'r', encoding='utf-8') as f:
            kg_dict = json.load(f)
    
    model = GLRAWithStructure(num_labels, processor.tokenizer, args, args.structural_embedding_dim)
    trainer = RETrainerWithStructure(train_data=train_dataloader, dev_data=dev_dataloader, test_data=test_dataloader,
                            model=model, processor=processor, args=args, logger=logger, kg_dict=kg_dict)
    trainer.train()
    trainer.test()
