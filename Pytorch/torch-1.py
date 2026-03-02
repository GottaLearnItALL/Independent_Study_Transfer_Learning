import torch
import numpy as np

# Creating data using tensors
data = [[1,2],[3,4]]
x_data = torch.tensor(data)

print(x_data)

# Creating data using numpy
np_array = np.array(data)
x_np = torch.from_numpy(np_array)
print(x_np)

# Creating data using tensors
x_ones = torch.ones_like(x_data)
print(f"Ones Tensor: \n {10, x_ones} \n")

x_zeros = torch.zeros_like(x_data)
print(f"Zeros Tensor: \n {x_zeros} \n")
print(f'Shape of x_data: {x_data.shape}')
print(f'Datatype of x_data: {x_data.dtype}')
print(f'Device x_data is stored on: {x_data.device}')


if torch.cuda.is_available():
    print(f'GPU is available and the device is: {torch.cuda.get_device_name(0)}')
else:
    print('GPU is not available')
