import torch
import torch.nn as nn
import torch.nn.functional as F

from omegaconf import OmegaConf

from unitraj.models.bevtraj.bevfusion import BEVFusion
from unitraj.models.bevtraj.loss_utils import Criterion
from unitraj.models.bevtraj.pre_encoder import BEVTrajPreEncoder
from unitraj.models.bevtraj.scene_context_encoder import BEVTrajSceneContextEncoder
from unitraj.models.bevtraj.decoder import BEVTrajDecoder
from unitraj.models.bevtraj.custom_lr_sched import WarmupCosLR, fija_lr_de_epoca
from unitraj.models.base_model import BaseModel
from unitraj.models.bevtraj.utility import batch_nms


class BEVTraj(BaseModel):
    def __init__(self, config):
        super(BEVTraj, self).__init__(config)
        
        self.config = OmegaConf.to_container(config, resolve=True)
        self.optimizer_cfg = self.config['optimizer']
        self.scheduler_cfg = self.config['scheduler']
        
        bev_feat_dim = sum(config['SENSOR_ENCODER']['decoder']['neck']['out_channels'])
        sc_feat_dim = config['SCENE_CONTEXT_ENCODER']['d_model']
        dec_dim = config['DECODER']['d_model']
        
        self.pre_encoder = BEVTrajPreEncoder(self.config['PRE_ENCODER'])
        # TESIS: numeros aleatorios COMUNES entre brazos. Con `aislar_rng_encoder`, todo
        # lo que va despues del encoder se inicializa desde una sub-semilla sacada ANTES
        # de construirlo, asi que no depende de como se inicialice el encoder. MEDIDO el
        # 03/10/2026 (tools/prueba_instrumento_v2.py, T2): en v1 ya salia identico entre
        # A y B (init_weights no consume numeros aleatorios); se mantiene como garantia
        # barata frente a cambios futuros del encoder (p. ej. una init_cfg aleatoria) y
        # la prueba T2 lo verifica. Apagado por defecto: las corridas historicas se
        # reproducen igual.
        aislar = bool(self.config.get('aislar_rng_encoder', False))
        if aislar:
            sub_semilla = int(torch.randint(0, 2**31 - 1, (1,)).item())
        self.sensor_encoder = BEVFusion(**self.config['SENSOR_ENCODER'])
        if aislar:
            torch.manual_seed(sub_semilla)
        self.scene_context_encoder = BEVTrajSceneContextEncoder(
                        self.config['SCENE_CONTEXT_ENCODER'], config['PRE_ENCODER']['d_model'], bev_feat_dim)
        self.decoder = BEVTrajDecoder(self.config['DECODER'])
        self.criterion = Criterion(self.config['loss'])
        
        self.bev_feat_down = nn.Sequential(
                nn.Conv2d(bev_feat_dim, dec_dim, kernel_size=1),
                nn.GroupNorm(num_groups=8, num_channels=dec_dim),
                nn.ReLU()
            ) if dec_dim != bev_feat_dim else nn.Identity()
        self.sc_feat_down = nn.Sequential(
                nn.Linear(sc_feat_dim, dec_dim),
                nn.LayerNorm(dec_dim),
                nn.ReLU()
            ) if dec_dim != sc_feat_dim else nn.Identity()
        
        # TESIS: el exp. 18 del proyecto MOTF se invalido por optimizar pesos
        # pre-entrenados a la LR del decoder. Aca se declara explicitamente.
        self.freeze_sensor_encoder = self.config.get('freeze_sensor_encoder', False)
        self.sensor_encoder_lr_mult = self.config.get('sensor_encoder_lr_mult', 1.0)
        # TESIS (16/11/2026, E1 de PREREGISTRO_C2_TRAS_CONGELADO): BatchNorm del encoder FIJO aunque el encoder entrene
        # (etapa de ajuste fino del LP-FT). Apagado por defecto: ningun config anterior cambia. Ver train().
        self.encoder_bn_fijo = bool(self.config.get('encoder_bn_fijo', False))
        # TESIS: posicion del origen del LiDAR en el marco del vehiculo (x adelante,
        # y izquierda), en metros; None = comportamiento original. Ver prepare_decoder_input.
        off = self.config.get('lidar_origin_offset', None)
        self.lidar_origin_offset = None if off is None else (float(off[0]), float(off[1]))
        # TESIS: brazo Z. Se le entrega al decoder el BEV de OTRA escena, en train y en
        # eval. Responde a "¿aporta algo la escena, o el modelo predice solo del
        # historico del agente?". Si Z empata con el brazo mas fuerte, todo el aparato
        # de sensores no esta haciendo nada y ninguna comparacion de encoders significa
        # nada. No se usan ceros: el exp. 32 de MOTF mostro que una entrada nula fabrica
        # ventajas espurias por escala de inicializacion.
        self.shuffle_bev = self.config.get('shuffle_bev', False)
        if self.shuffle_bev:
            from collections import deque
            self._bev_buffer = deque(maxlen=16)
            print("[Z] BRAZO Z ACTIVO: el BEV se sustituye por el de otra escena")
        # TESIS (09/12/2026, lineas 2 y 3 de tesis_lidar/docs/PREREGISTRO_USO_DE_LA_ESCENA_2026-12-09.md, §3.2): mezcla de
        # escenas SOLO al entrenar. Con probabilidad mezcla_bev_p por muestra, el decoder recibe el BEV de otra muestra de
        # OTRA escena (busqueda en los ultimos BEV de entrenamiento, guardados con su escena). p = 0,5 es la regularizacion
        # (C_mix) y p = 1 el suelo «solo historias» con las entradas de C (Z_C). Frente a shuffle_bev (el brazo Z antiguo),
        # que tambien mezclaba al EVALUAR (la evaluacion oficial dejaba de valer) y podia tomar un donante de la misma
        # escena: aqui la evaluacion ve siempre su BEV y el donante nunca es de la misma escena. Generador propio,
        # random.Random(torch.initial_seed()), para no alterar los demas flujos aleatorios. Con aislar_rng_encoder (los
        # configs congelados) esa semilla es la sub-semilla del decoder (torch.manual_seed de mas arriba), no la de set_seed:
        # determinista y distinta por semilla. Al reanudar, el generador vuelve a empezar y el buffer se vacia: las decisiones
        # (Bernoulli independientes del dato) no sesgan, pero la corrida deja de ser bit a bit la de sin cortes. Apagado por
        # defecto: ningun config anterior cambia, y no crea pesos ni consume la semilla de torch (mismo decoder inicial).
        self.mezcla_bev_p = float(self.config.get('mezcla_bev_p', 0.0))
        if self.mezcla_bev_p > 0:
            if self.shuffle_bev or not 0 < self.mezcla_bev_p <= 1:
                raise ValueError(f"mezcla_bev_p={self.mezcla_bev_p}: va en (0, 1] y no se combina con shuffle_bev")
            import random
            from collections import deque
            self._mezcla_buf = deque(maxlen=16)
            self._mezcla_rng = random.Random(int(torch.initial_seed()))
            self._mezcla_cuenta = {'muestras': 0, 'mezcladas': 0, 'misma_escena': 0, 'sin_donante': 0}
            print(f"[MEZCLA] mezcla de escenas al entrenar: mezcla_bev_p={self.mezcla_bev_p} "
                  f"(generador propio, semilla {int(torch.initial_seed())})")
        if self.freeze_sensor_encoder:
            for p_ in self.sensor_encoder.parameters():
                p_.requires_grad = False
            self.sensor_encoder.eval()
        n_enc = sum(p_.numel() for p_ in self.sensor_encoder.parameters())
        n_enc_train = sum(p_.numel() for p_ in self.sensor_encoder.parameters() if p_.requires_grad)
        print(f"BEVTraj model initialized. sensor_encoder: {n_enc/1e6:.2f} M params, "
              f"{n_enc_train/1e6:.2f} M entrenables (freeze={self.freeze_sensor_encoder}, "
              f"lr_mult={self.sensor_encoder_lr_mult}, bn_fijo={self.encoder_bn_fijo})")
        
    def _barajar_bev(self, bev):
        """Sustituye el BEV de cada muestra por el de OTRA escena (brazo Z).

        Con lote > 1 basta una permutacion sin puntos fijos dentro del lote. Pero en
        esta maquina se entrena a lote 1 por memoria, y ahi no hay con quien barajar:
        una permutacion de un elemento es la identidad y el brazo Z seria el brazo
        normal disfrazado. Por eso se guarda un buffer de los ultimos BEV vistos y se
        toma uno de ahi.

        El BEV del buffer va DESPRENDIDO del grafo, asi que el encoder no recibe
        gradiente en este brazo. Es irrelevante mientras Z se corra con el encoder
        congelado, que es el protocolo primario en esta maquina; si algun dia se corre Z
        en el protocolo ajustado, hay que revisarlo.
        """
        import random
        B = bev.shape[0]
        if B > 1:
            idx = list(range(B))
            for i in range(B - 1, 0, -1):            # permutacion sin puntos fijos
                j = random.randint(0, i - 1)
                idx[i], idx[j] = idx[j], idx[i]
            if idx[0] == 0:
                idx[0], idx[1] = idx[1], idx[0]
            return bev[idx]
        if len(self._bev_buffer) > 0:
            otro = random.choice(self._bev_buffer)
            self._bev_buffer.append(bev.detach())
            return otro.to(bev.device).expand_as(bev) if otro.shape != bev.shape else otro.to(bev.device)
        self._bev_buffer.append(bev.detach())
        return bev          # solo el primer paso, con el buffer vacio

    def _mezclar_bev(self, bev, ids):
        """TESIS (09/12/2026): ver __init__ (mezcla_bev_p). ids = scenario_id de cada muestra («escena_agente_token»).
        Por muestra: con probabilidad p, el BEV de una muestra anterior de OTRA escena; despues la propia entra en la
        busqueda. Si no hay donante de otra escena (solo al empezar), se queda con el suyo y se cuenta. Desprendido del
        grafo: con el encoder congelado no cambia nada."""
        partes = []
        for b in range(bev.shape[0]):
            escena = str(ids[b]).split('_')[0]
            propia = bev[b:b + 1]
            self._mezcla_cuenta['muestras'] += 1
            if self._mezcla_rng.random() < self.mezcla_bev_p:
                otros = [x for x in self._mezcla_buf if x[1] != escena]
                if otros:
                    donante, esc_d = self._mezcla_rng.choice(otros)
                    self._mezcla_cuenta['mezcladas'] += 1
                    self._mezcla_cuenta['misma_escena'] += int(esc_d == escena)
                    partes.append(donante.to(bev.device))
                else:
                    self._mezcla_cuenta['sin_donante'] += 1
                    partes.append(propia)
            else:
                partes.append(propia)
            self._mezcla_buf.append((propia.detach(), escena))
        return torch.cat(partes, 0)

    def on_train_epoch_end(self):
        # TESIS (09/12/2026): control de manipulacion de la mezcla, por epoca (§3.3: fraccion mezclada = p +- 0,01; donantes
        # de la misma escena <= 1 %, que por construccion son 0)
        if self.mezcla_bev_p > 0:
            c = self._mezcla_cuenta
            n = max(c['muestras'], 1)
            print(f"[MEZCLA] epoca {int(self.current_epoch)}: {c['mezcladas']} de {c['muestras']} muestras con el BEV de otra "
                  f"escena ({c['mezcladas'] / n:.4f}); donantes de la misma escena {c['misma_escena']}; sin donante "
                  f"{c['sin_donante']}", flush=True)
            self._mezcla_cuenta = {k: 0 for k in c}

    def train(self, mode=True):
        """TESIS: con el encoder congelado, mantenerlo en eval SIEMPRE.

        `requires_grad=False` congela los pesos pero NO el BatchNorm: sus buffers no
        son parametros. Lightning llama a `model.train()` al empezar cada epoca y eso
        devolvia las 37 capas de BN del encoder al modo entrenamiento, donde normalizan
        con la estadistica del lote y ademas actualizan running_mean/running_var.

        MEDIDO (23/09/2026): con freeze=True y model.train(), 35 de 37 capas cambiaron
        su running_mean tras CINCO pasadas hacia adelante, con un cambio maximo de
        0,4231. Con el encoder en eval, cero de 37.

        Rompia el protocolo congelado dos veces. Primera, las caracteristicas BEV
        derivan entre epocas, asi que no se pueden cachear como dice el diseno. Segunda,
        y peor: un encoder ALEATORIO (brazo A) adapta sus estadisticas a los datos
        gratis, sin un solo gradiente, lo que le favorece y disimula la ventaja del
        pre-entrenamiento. Es justo el tipo de sesgo silencioso que invalidaria la
        medicion central de la tesis.

        En el protocolo AJUSTADO no se toca: ahi el encoder debe entrenar. Queda dicho,
        eso si, que `sensor_encoder_lr_mult` frena los pesos pero NO la adaptacion del
        BatchNorm, que va a velocidad completa porque no depende de la LR.
        """
        super().train(mode)
        if self.freeze_sensor_encoder:
            self.sensor_encoder.eval()
        elif self.encoder_bn_fijo:
            # TESIS (16/11/2026, E1): solo las capas de BatchNorm del encoder en eval. No normalizan con el lote ni
            # actualizan running_mean/var (con el encoder en modo entrenamiento cambian en 5 pasadas: medido el
            # 23/09); el resto del encoder entrena normal. Lightning llama a train() al empezar cada epoca.
            for m in self.sensor_encoder.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def forward(self, batch):
        traj_data = batch['traj_data']['input_dict']
        sensor_data = batch['sensor_data']
        ego_dynamics = self.prepare_decoder_input(traj_data)
        
        # encoding
        pre_encoder_emb = self.pre_encoder(traj_data)
        bev_feature = self.sensor_encoder.get_bev_feature(sensor_data['batch_input_dict'], sensor_data['data_samples'])
        if self.shuffle_bev:
            bev_feature = self._barajar_bev(bev_feature)
        elif self.training and self.mezcla_bev_p > 0:
            bev_feature = self._mezclar_bev(bev_feature, traj_data['scenario_id'])
        agent_feature, dense_future_feature, dense_future_pred, dense_future_goal = self.scene_context_encoder(
            traj_data, pre_encoder_emb, bev_feature, ego_dynamics
        )
        
        # decoding
        bev_feature = self.bev_feat_down(bev_feature)
        agent_feature = self.sc_feat_down(agent_feature)
        dense_future_feature = self.sc_feat_down(dense_future_feature)
        agent_valid_mask = traj_data['obj_trajs_mask'].any(dim=-1)
        dense_obj_valid_mask = agent_valid_mask[:, :dense_future_pred.size(1)]
        output = self.decoder(
            agent_feature,
            dense_future_feature,
            bev_feature,
            ego_dynamics,
            dense_future_pred=dense_future_pred,
            agent_valid_mask=agent_valid_mask,
            dense_obj_valid_mask=dense_obj_valid_mask,
            target_idx=traj_data['track_index_to_predict'],
        )
        
        # get loss
        output['dense_future_pred'] = dense_future_pred
        output['dense_future_goal'] = dense_future_goal
        loss = self.get_loss(traj_data, output)
        
        last_logit = output['predicted_probability'][-1]
        last_prob = F.softmax(last_logit, dim=-1)
        initial_traj = output['predicted_trajectory'][0].permute(2, 0, 1, 3)
        last_traj = output['predicted_trajectory'][-1].permute(2, 0, 1, 3)

        predicted_goal_position = output['predicted_goal_position']
        last_traj, last_prob, ret_idxs = batch_nms(last_traj, last_prob, dist_thresh=2.5, num_ret_modes=10)
        batch_idx = torch.arange(last_traj.size(0), device=ret_idxs.device)[:, None]
        initial_traj = initial_traj[batch_idx, ret_idxs]
        goal_position = predicted_goal_position[
            batch_idx, ret_idxs
        ].permute(1, 0, 2).contiguous()
        
        prediction = {'predicted_probability': last_prob,
                      'initial_predicted_trajectory': initial_traj,
                      'predicted_trajectory': last_traj,
                      'dense_future_pred': dense_future_pred,
                      'dense_future_goal': dense_future_goal,
                      'goal_position': goal_position}
        
        return prediction, loss

    
    def get_loss(self, traj_data, prediction):
        ground_truth = []
        decoder_gt = torch.cat(
            [traj_data['center_gt_trajs'], traj_data['center_gt_trajs_mask'].unsqueeze(-1)],
            dim=-1
        )
        ground_truth.append(decoder_gt)
        dense_future_gt = {'obj_trajs_future_state': traj_data['obj_trajs_future_state'], 'obj_trajs_future_mask': traj_data['obj_trajs_future_mask']}
        ground_truth.append(dense_future_gt)
        loss = self.criterion(prediction, ground_truth, traj_data['center_gt_final_valid_idx'])
        
        return loss
    
    def prepare_decoder_input(self, traj_data):
        agents_in = traj_data['obj_trajs'] # (B, N, t, _)
        B_idx = torch.arange(agents_in.size(0), device=agents_in.device)
        ego_idx = traj_data['ego_index']
        
        # ego-vehicle dynamics
        ego_dynamics = {
            'ego_x': agents_in[B_idx, ego_idx, -1, 0:1], # (B, 1)
            'ego_y': agents_in[B_idx, ego_idx, -1, 1:2], # (B, 1)
            'ego_sin': agents_in[B_idx, ego_idx, -1, -6:-5], # (B, 1)
            'ego_cos': agents_in[B_idx, ego_idx, -1, -5:-4], # (B, 1)
        }

        # TESIS: el BEV esta centrado en el ORIGEN DEL LIDAR, no en el del vehiculo. En
        # nuScenes el sensor va 0,8911/0,9437/0,9858 m por delante (lidar2ego, y = 0);
        # el original tomaba la posicion del vehiculo como centro del BEV y todo lo que
        # lee o escribe en el BEV quedaba ~0,94 m desplazado hacia atras. MEDIDO el
        # 02/10/2026: los aciertos de posicion en el BEV mejoraron claramente al
        # corregirlo (cifras en el registro de la tesis, no en este repositorio). Solo se traslada: el giro de -90 grados del marco LiDAR ya lo
        # compensa la convencion de muestreo (verificado en el mismo diagnostico).
        # Todas las transformaciones target<->BEV leen ego_x/ego_y de aqui.
        off = self.lidar_origin_offset
        if off is not None:
            s, c = ego_dynamics['ego_sin'], ego_dynamics['ego_cos']
            ego_dynamics['ego_x'] = ego_dynamics['ego_x'] + off[0] * c - off[1] * s
            ego_dynamics['ego_y'] = ego_dynamics['ego_y'] + off[0] * s + off[1] * c

        return ego_dynamics
    
    def configure_optimizers(self):
        # TESIS: grupos separados. Sin esto, el encoder pre-entrenado se optimiza
        # a la misma LR que un decoder que arranca aleatorio.
        cfg = dict(self.optimizer_cfg)
        base_lr = float(cfg.pop('lr'))
        # TESIS: OJO. WarmupCosLR reescribe la LR de TODOS los grupos en cada avance
        # (POR EPOCA, el intervalo por defecto de Lightning; la auditoria del 09/10 corrigio
        # el "en cada paso" de este comentario) como scheduler.lr * lr_scale, y su
        # _initial_step la fija ya en la epoca 0 (lr/3), asi que el 'lr' que se pone aca
        # nunca se usa: manda `scheduler.lr`. Si las dos
        # claves del config difieren, cambiar `optimizer.lr` no tiene ningun efecto
        # y no hay aviso. Como la tesis exige declarar la LR del encoder en cada
        # tabla de resultados, se verifica que coincidan.
        sched_lr = float(self.scheduler_cfg.get('lr', base_lr))
        if abs(sched_lr - base_lr) > 1e-12:
            raise ValueError(
                f"optimizer.lr ({base_lr}) y scheduler.lr ({sched_lr}) difieren. "
                f"WarmupCosLR usa el del scheduler y descarta el del optimizador: "
                f"iguale ambos en el config para que la LR reportada sea la real.")
        enc_ids = {id(p_) for p_ in self.sensor_encoder.parameters()}
        enc_params = [p_ for p_ in self.parameters() if id(p_) in enc_ids and p_.requires_grad]
        rest_params = [p_ for p_ in self.parameters() if id(p_) not in enc_ids and p_.requires_grad]
        # 'lr_scale' es lo que respeta WarmupCosLR en cada avance; sin el, el
        # scheduler reescribe la LR de todos los grupos con el mismo valor.
        groups = [{'params': rest_params, 'lr': base_lr, 'lr_scale': 1.0}]
        if enc_params:
            groups.append({'params': enc_params,
                           'lr': base_lr * self.sensor_encoder_lr_mult,
                           'lr_scale': self.sensor_encoder_lr_mult})
        print(f"[optim] grupos: decoder/otros lr={base_lr} ({sum(p_.numel() for p_ in rest_params)/1e6:.2f} M) | "
              f"sensor_encoder lr={base_lr * self.sensor_encoder_lr_mult} "
              f"({sum(p_.numel() for p_ in enc_params)/1e6:.2f} M)")
        optimizer = torch.optim.AdamW(groups, **cfg)
        scheduler = WarmupCosLR(optimizer, **self.scheduler_cfg)

        return [optimizer], [scheduler]

    def on_train_epoch_start(self):
        # TESIS (auditoria 09/10/2026): la LR de cada epoca se fija aqui como funcion PURA
        # de la epoca. Lightning 2.1 avanza el scheduler una vez de mas en la primera epoca
        # tras reanudar (fit_loop.on_advance_end con restarting=True): calibra_B, reanudada
        # en el paso 5000, entreno las epocas 3-14 con la LR de la epoca siguiente, sin
        # ningun aviso. En una corrida sin cortes last_epoch ya vale la epoca y esto no
        # cambia nada (tools/prueba_lr_por_epoca.py); tras una reanudacion lo corrige.
        sch = self.lr_schedulers()
        if sch is None:
            return
        e = int(self.current_epoch)
        lrs, traia = fija_lr_de_epoca(sch, e)
        if traia != e:
            print(f"[lr] AVISO: el scheduler llego a la epoca {e} con last_epoch={traia}; se fijo a {e}")
        # RegistraValidacion la escribe en validacion.jsonl: es la LR con que se entreno
        # la epoca (al validar, el scheduler ya avanzo a la siguiente).
        self._lr_epoca = lrs
        print(f"[lr] epoca {e}: " + ", ".join(f"{l:.6e}" for l in lrs), flush=True)
    
    def training_step(self, batch, batch_idx):
        prediction, loss = self.forward(batch)
        self.log_info(batch['traj_data'], batch_idx, prediction, status='train')
        # TESIS (17/11/2026, pedido de la orientadora): la loss del predictor por epoca. El original la calculaba y no la
        # registraba en ningun sitio. Solo se registra (detach): no cambia el entrenamiento.
        self.log('train/loss', loss.detach(), on_step=False, on_epoch=True, sync_dist=True,
                 batch_size=batch['traj_data']['batch_size'])
        return loss

    def validation_step(self, batch, batch_idx):
        prediction, loss = self.forward(batch)
        self.log_info(batch['traj_data'], batch_idx, prediction, status='val')
        self.log('val/loss', loss.detach(), on_step=False, on_epoch=True, sync_dist=True,   # TESIS (17/11/2026)
                 batch_size=batch['traj_data']['batch_size'])
        return loss
