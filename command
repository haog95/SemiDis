python eval.py --load_path /hpc2hdd/home/aimslab/gsh/Semi-supervised-learning/saved_models/usb_cv/fixmatch_cifar100_200_0/model_best.pth --net vit_small_patch2_32 --dataset cifar100 --num_classes 100 --data_dir ./data --img_size 32

python train.py --c config/usb_cv/fixmatch/fixmatch_cifar100_200_0.yaml