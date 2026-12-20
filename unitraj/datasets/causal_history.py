"""TESIS: nuScenes Prediction, keyframes cada cinco muestras de 100 ms."""
import numpy as np


def backward(values, valid):
    """Pendiente de los últimos 500 ms sin atravesar ninguna ausencia."""
    result = np.zeros_like(values)
    available = np.zeros_like(valid, dtype=bool)
    if valid.shape[-1] >= 6:
        available[..., 5:] = np.lib.stride_tricks.sliding_window_view(
            valid, 6, axis=-1).all(axis=-1)
        result[..., 5:, :] = (values[..., 5:, :] - values[..., :-5, :]) / 0.5
        result[~available] = 0
    return result, available


def repair(past, mode='completo'):
    if mode == 'minimo':
        # El conversor ya guardó (p[t] - p[t-1]) / 0.1 en t-1.
        past[..., -1, 7:9] = 0
        if past.shape[-2] >= 2:
            valid = (past[..., -2:, -1] > 0).all(axis=-1)
            past[..., -1, 7:9] = np.where(valid[..., None], past[..., -2, 7:9], 0)
        return
    # TESIS: incluso un cero del conversor puede revelar una desaparición futura.
    # Reemplazar toda la serie antes de extraer centros y rotar a coordenadas locales.
    past[..., 7:9], _ = backward(past[..., :2], past[..., -1] > 0)


def acceleration(local):
    # TESIS: una posición válida no garantiza una velocidad disponible. No derivar
    # el relleno ni copiar la segunda aceleración sobre la primera observación.
    _, available = backward(local[..., :2], local[..., -1] > 0)
    return backward(local[..., 7:9], available)[0]


def mask_attributes(data, parts, masked):
    # TESIS: el bloque de tiempo crece con la historia. Los índices fijos
    # silenciaban marcas de tiempo en vez de velocidad, rumbo o aceleración.
    masked = set(masked) & {'z_axis', 'size', 'heading', 'velocity', 'acceleration'}
    offset = 0
    for name, part in parts.items():
        end = offset + part.shape[-1]
        if name in masked:
            data[..., offset:end] = 0
        offset = end
    assert offset == data.shape[-1]
