import cv2
import numpy as np
import torch
from PIL import Image


def generate_gradcam(model, device, tensor, target_layer) -> np.ndarray:
    activations = []
    gradients = []

    def forward_hook(_, __, output):
        activations.append(output.detach())

    def backward_hook(_, grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    handle_forward = target_layer.register_forward_hook(forward_hook)
    handle_backward = target_layer.register_full_backward_hook(backward_hook)
    tensor = tensor.to(device)
    model.zero_grad()
    output = model(tensor)
    target = output[0, output.argmax(dim=1)]
    target.backward()
    handle_forward.remove()
    handle_backward.remove()

    weights = gradients[0].mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations[0]).sum(dim=1).squeeze()
    cam = torch.relu(cam)
    cam = cam.detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cv2.resize(cam, (224, 224))
    return cam
