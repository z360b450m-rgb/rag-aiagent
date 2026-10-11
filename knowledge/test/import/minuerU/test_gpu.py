import torch


print("PyTorch:", torch.__version__)
print(f'是否支持GPU{torch.cuda.is_available()}')
print(f'设备名{torch.cuda.get_device_name()}')

# mineru -p <input_path> -o <output_path>
#mineru -p G:\\pycharm\\shopkeeper_brain\\knowledge\\processor\\import_process\\import_temp_dir\\万用表的使用.pdf -o G:\\pycharm\\shopkeeper_brain\\knowledge\\test\\output_temp_test