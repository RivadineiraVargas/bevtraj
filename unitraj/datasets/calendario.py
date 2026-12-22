"""TESIS (M2, 22/12/2026): población de objetivos elegida por el pasado y calendario fijo de muestras por época.

La lista oficial de predicción de nuScenes elige objetivos por lo que hacen DESPUÉS del corte: en las 103 escenas de E2 no hay
ninguno que esté quieto y siga quieto. La población nueva la prepara tesis_lidar/tools/m2_*.py, que escribe la caché y un manifiesto
JSON con, por semilla y época, la secuencia exacta de muestras. Aquí solo se sirve esa secuencia y se comprueba que se sirvió.
"""
import hashlib
import json

import pytorch_lightning as pl
from torch.utils.data.distributed import DistributedSampler


def identidad(par):
    return str(par[0]), str(par[1])


def lee_manifiesto(ruta):
    m = json.load(open(ruta))
    if m.get('esquema') != 'm2_v1':
        raise ValueError(f'{ruta}: no es un manifiesto m2_v1')
    cuerpo = json.dumps([m['muestras'], m['calendario']], sort_keys=True, separators=(',', ':'))
    if hashlib.sha256(cuerpo.encode()).hexdigest() != m['sha256']:
        raise ValueError(f'{ruta}: manifiesto alterado')
    return m


class CalendarioSampler(DistributedSampler):
    """Sirve en la época e la fila e del calendario.

    TESIS: hereda de DistributedSampler a propósito. Con la estrategia DDP, Lightning 2.1 sustituye cualquier otro muestreador
    (o lo envuelve) y solo llama a set_epoch si existe; siendo de esta clase lo deja intacto y avanza la época por él.
    """
    def __init__(self, dataset, manifiesto, seed):
        super().__init__(dataset, num_replicas=1, rank=0, shuffle=False, seed=seed)
        m = lee_manifiesto(manifiesto)
        traj = dataset.traj_dataset
        donde = {identidad(traj.data_loaded[k]['identity']): i for i, k in enumerate(traj.data_loaded_keys)}
        if len(donde) != len(traj.data_loaded_keys):
            raise ValueError('identidades repetidas en la caché de M2')
        self.muestras = [identidad(x) for x in m['muestras']]
        faltan = [x for x in self.muestras if x not in donde]
        if faltan:
            raise ValueError(f'{len(faltan)} muestras del manifiesto no están en la caché, p. ej. {faltan[0]}')
        plan = m['calendario'][str(seed)]           # KeyError si la semilla no está planificada: no se improvisa
        if len({len(f) for f in plan}) != 1:
            raise ValueError('épocas de distinta longitud')
        self.plan = plan
        self.filas = [[donde[self.muestras[i]] for i in f] for f in plan]
        self.num_samples = self.total_size = len(self.filas[0])

    def __iter__(self):
        if self.epoch >= len(self.filas):
            raise ValueError(f'el calendario tiene {len(self.filas)} épocas y se pidió la {self.epoch}')
        return iter(self.filas[self.epoch])

    def __len__(self):
        return self.num_samples


class CompruebaCalendario(pl.Callback):
    """TESIS: compara CADA lote servido con el calendario y aborta si difiere. El cargador puede sustituir una muestra por otra al
    azar (CombinedNuScenes._rand_another) y una reanudación puede servir el orden de otra época; ninguna de las dos avisa."""
    def __init__(self, sampler):
        self.s = sampler

    def on_train_epoch_start(self, trainer, pl_module):
        self.i = 0

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        d = batch['traj_data']['input_dict']
        fila = self.s.plan[trainer.current_epoch]
        for sid, oid in zip(d['scenario_id'], d['center_objects_id']):
            esperado = self.s.muestras[fila[self.i]]
            if identidad((sid, oid)) != esperado:
                raise RuntimeError(f'[calendario] época {trainer.current_epoch}, muestra {self.i}: {identidad((sid, oid))}, se esperaba {esperado}')
            self.i += 1

    def on_train_epoch_end(self, trainer, pl_module):
        if self.i != len(self.s):
            raise RuntimeError(f'[calendario] época {trainer.current_epoch}: {self.i} muestras de {len(self.s)}')
        print(f'[calendario] epoca {trainer.current_epoch} conforme: {self.i} muestras', flush=True)
