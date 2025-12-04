% =========================================================================
% simVLC_baseline_huffman_semantic.m — Baseline optimizado + Huffman + Semantic
% =========================================================================
% Descripción general:
% - Simulación VLC con canal LOS, ISI opcional e interferentes ópticos.
% - Modo 'baseline' transmite la imagen en bruto (bits RGB).
% - Modo 'huffman' comprime por bytes con Huffman (diccionario adaptado a la imagen).
% - Modo 'semantic' integra un autoencoder en Python (encode/decoder vía .npy usando
%   la librería npy-matlab) y transmite el vector latente cuantizado como floats
%   (por ahora, 32 bits/float; ajustes de budget llegarán después).
% - Sin flicker (eliminado del modelo de ruido).
% - Resultados (básicos): BER, SNR(dB), latencia, energía TX/CPU, eficiencia.
% - Gráficos: BER vs distancia, SNR vs distancia, Eficiencia vs distancia.
%
% Requisitos:
% • Communications Toolbox (huffmandict/huffmanenco/huffmandeco) para el modo huffman.
% • npy-matlab en el path (readNPY.m / writeNPY.m) para el modo semantic.
% • Python disponible ("python" en PATH) y script semantic_model.py con modos
%   'encode' y 'decode'.
%
% Notas de implementación:
% • Coherencia de bits: MSB-first ('left-msb') para todos los empaquetados.
% • En 'semantic' se envían floats (single, 32 bps) sin side-info extra.
% • Se incluye un intento de PSNR/SSIM opcional (si hay IPT), pero no se promedia ni
%   grafica para mantener métricas mínimas.
%
% Autor: Tú (extendido a partir del baseline optimizado)
% Fecha: 2025-10-30
% =========================================================================

clear; clc; close all;

%% 1) CONFIGURACIÓN, I/O Y SEED -----------------------------------------
C   = config_sim();              % Configuración + selector de modo
OUT = make_output_dirs(C.mode);  % Directorios de salida por modo
rng(C.seed,'twister');           % Reproducibilidad

%% 2) CARGA DE IMAGEN Y PRUEBA DE CONVERSIÓN ----------------------------
[Irgb_in, meta] = load_sample_image(C);
orig_bits = image_to_bits(Irgb_in);
Ichk = bits_to_image(orig_bits, C.imgSize);
assert(nnz(Ichk~=Irgb_in)==0, 'image_to_bits/bits_to_image no son inversas');

figure('Name','Imagen de Entrada');
imshow(Irgb_in); title(sprintf('Entrada: %s (idx=%d)', meta.source, meta.index));
imwrite(Irgb_in, fullfile(OUT.figures_dir,'input_image.png'));

%% 3) SELECCIÓN DE MODO Y PAYLOAD ---------------------------------------
cpu_time_enc = 0; huff_dict = [];
switch C.mode
  case 'baseline'
    payload_bits = orig_bits;
    fprintf('[Modo] baseline — sin compresión.\n');

  case 'huffman'
    fprintf('[Modo] huffman — codificando...\n');
    t0 = tic;
    [payload_bits, huff_dict] = huffman_encode_payload(orig_bits);
    cpu_time_enc = toc(t0);
    fprintf('  Ratio compresión = %.2f:1 (orig=%d, comp=%d bits)\n', ...
            numel(orig_bits)/numel(payload_bits), numel(orig_bits), numel(payload_bits));
    fprintf('  Tiempo codificación = %.4f s\n', cpu_time_enc);

  case 'semantic'
    fprintf('[Modo] semantic — Python encode (autoencoder) ...\n');
    if ~exist(C.temp_dir,'dir'), mkdir(C.temp_dir); end

    % 1) Codificación semántica una sola vez
    imwrite(Irgb_in, C.temp_input_image_path);
    cmd = sprintf('python "%s" encode --image_path "%s" --model_path "%s" --vector_path "%s" --latent_dim %d', ...
        C.python_script_path, C.temp_input_image_path, C.semantic_model_path, C.temp_latent_vector_path, C.semantic_dim);
    t0 = tic; [st,outp] = system(cmd); cpu_time_enc = toc(t0);
    if st~=0, error('Python encode fallo: %s', outp); end

    % 2) Cargar vector latente y pasarlo a bits
    Z = read_npy_wrapper(C.temp_latent_vector_path);  % [1, latent_dim]
    if ~isa(Z,'single'), Z = single(Z); end
    payload_bits = float_vector_to_bits(Z(:));
    fprintf('  Latente: %dx1 floats → %d bits\n', numel(Z), numel(payload_bits));

    % 3) Medir costo de DECODIFICAR una sola vez (cpu_time_dec_ref)
    %    (usando el vector latente perfecto, sin errores de canal)
    write_npy_wrapper(reshape(Z, [1,numel(Z)]), C.temp_latent_vector_rx_path);
    cmd_dec = sprintf('python "%s" decode --vector_path "%s" --model_path "%s" --output_path "%s" --latent_dim %d', ...
        C.python_script_path, C.temp_latent_vector_rx_path, C.semantic_model_path, C.temp_output_image_path, C.semantic_dim);
    t1 = tic; [st2,out2] = system(cmd_dec); cpu_time_dec_ref = toc(t1);
    if st2~=0, warning('Python decode (referencia) fallo: %s', out2); cpu_time_dec_ref = 0; end

    % Guardamos este tiempo de referencia en la estructura C (o en una var global)
    C.cpu_time_dec_ref = cpu_time_dec_ref;



  otherwise
    error('C.mode debe ser ''baseline'', ''huffman'' o ''semantic''.');
end

% Frame (preamble + header + payload + crc)
preamble = repmat([1 0], 1, C.preamble_bits/2);
header   = randi([0 1], 1, C.header_bits);
crc      = randi([0 1], 1, C.CRC_bits);
frame_bits = logical([preamble, header, payload_bits, crc]);

% Parámetros discretos
sps = round(C.Fs/C.Rb);
preamble_len = numel(preamble);

%% 4) BUCLE DE BARRIDO Y PROMEDIOS --------------------------------------
fprintf('Iniciando simulación %s...\n', C.mode);
Nd   = numel(C.d_list);
Nfov = numel(C.FOV_list_deg);
Nbg  = numel(C.Pbg_list);
Ncomb = Nd * Nfov * Nbg;

results(Ncomb) = struct( ...
  'd',[], 'FOV',[], 'Pbg',[], ...
  'BER_mean',[], 'SNR_dB_mean',[], 'L_mean',[], 'jitter',[], ...
  'E_TX_mean',[], 'E_CPU_mean',[], 'eta_mean',[], ...
  'Ccap_mean',[], 'goodput_mean',[], 'eta_SE_mean',[], ...
  'PSNR_mean',[]);

idx = 0;

for id = 1:Nd
  for ifov = 1:Nfov
    for ibg = 1:Nbg

      d       = C.d_list(id);
      fov_deg = C.FOV_list_deg(ifov);
      Pbg     = C.Pbg_list(ibg);
      fprintf('Simulando: d=%.1fm, FOV=%d°, Pbg=%.1fmW\n', d, fov_deg, Pbg*1e3);

      % Geometría del concentrador para este FOV
      C_run      = C;
      C_run.FOV  = deg2rad(fov_deg);
      denom      = max(sin(C_run.FOV), 1e-6);   % protección numérica
      C_run.gain_conc = (C_run.n_refr^2) / (denom^2);

      % Buffers de métricas
      BER_list     = zeros(1,C.Nframes);
      SNR_list     = zeros(1,C.Nframes);
      L_list       = zeros(1,C.Nframes);
      E_TX_list    = zeros(1,C.Nframes);
      E_CPU_list   = zeros(1,C.Nframes);
      Ccap_list    = zeros(1,C.Nframes);
      GOODPUT_list = zeros(1,C.Nframes);
      ETASE_list   = zeros(1,C.Nframes);
      PSNR_list    = zeros(1,C.Nframes);

      % ======= BUCLE DE TRAMAS =======
      for k = 1:C.Nframes
        % --- TX+CANAL+RX ---
        tx_wave = modulate_ook(frame_bits, C_run);
        [rx_current, ~, SNR_lin, Hdc] = channel_warehouse(tx_wave, C_run, d, Pbg);
        [bits_hat, L_tx_bits, L_proc] = demod_and_decode(rx_current, C_run, sps, preamble_len, Hdc);

        % --- Extracción de payload recibido (segura) ---
        start_pl  = C.preamble_bits + C.header_bits + 1;
        stop_pl   = start_pl + numel(payload_bits) - 1;
        rx_payload = safe_slice(bits_hat, start_pl, stop_pl);
        if numel(rx_payload) < numel(payload_bits)
          rx_payload(end+1:numel(payload_bits)) = false; % padding si faltó
        end

        % --- Decodificación y métricas (comparación adecuada) ---
        cpu_time_dec = 0;
        ref_bits     = [];

        switch C.mode
          case 'huffman'
            t1 = tic;
            rx_decoded   = huffman_decode_payload(rx_payload, huff_dict, numel(orig_bits));
            cpu_time_dec = toc(t1);
            ref_bits     = orig_bits;

          case 'semantic'
            % No se llama a Python aquí. Solo BER sobre latente.
            rx_decoded   = rx_payload;
            ref_bits     = payload_bits;
            cpu_time_dec = C.cpu_time_dec_ref;  % coste medio decoder

          otherwise  % baseline
            rx_decoded = rx_payload;
            ref_bits   = orig_bits;
        end

        M = calculate_metrics(ref_bits, rx_decoded, ...
                              SNR_lin, L_tx_bits/C.Rb, L_proc, ...
                              C, cpu_time_enc, cpu_time_dec);

        % --- Acumular métricas ---
        BER_list(k)      = M.BER;
        SNR_list(k)      = 10*log10(M.SNR + eps);
        L_list(k)        = M.L_total;
        E_TX_list(k)     = M.E_TX;
        E_CPU_list(k)    = M.E_CPU;
        Ccap_list(k)     = M.C;
        GOODPUT_list(k)  = M.goodput;
        ETASE_list(k)    = M.eta_SE;

        % --- PSNR (baseline / huffman) solo en la primera trama ----------
        if ~strcmp(C.mode,'semantic')
          if k == 1
              Irec_frame   = bits_to_image(rx_decoded, C.imgSize);
              psnr_ref     = compute_psnr(Irgb_in, Irec_frame);
          end
          % Guardamos el mismo valor en la lista (se corregirá abajo si quieres)
          PSNR_list(k) = psnr_ref;
        end


        % --- Guardar reconstrucción ejemplo (primera trama) --------------
        if k == 1
          if strcmp(C.mode,'semantic')
            % Decodificación del latente recibido (para ver el efecto del canal)
            Z_rx = bits_to_float_vector(rx_payload);
            write_npy_wrapper(reshape(Z_rx, [1,numel(Z_rx)]), C.temp_latent_vector_rx_path);

            cmd = sprintf('python "%s" decode --vector_path "%s" --model_path "%s" --output_path "%s" --latent_dim %d', ...
              C.python_script_path, C.temp_latent_vector_rx_path, C.semantic_model_path, C.temp_output_image_path, C.semantic_dim);

            [st3,out3] = system(cmd);
            if st3~=0
              warning('Python decode (ejemplo) fallo: %s', out3);
            end

            Ir = safe_read_png(C.temp_output_image_path, C.imgSize);
            imwrite(Ir, fullfile(OUT.figures_dir, ...
                sprintf('recon_semantic_d%.1f_fov%d_pbg%.1f.png', d, fov_deg, Pbg*1e3)));

            % PSNR para el modo semántico (solo k=1, luego se replica)
            PSNR_list(k) = compute_psnr(Irgb_in, Ir);

          else
            reconstruct_and_save_sample_image(rx_decoded, C_run, OUT, d, fov_deg, Pbg);
          end
        end

      end % fin bucle de tramas

      % Si estamos en modo semantic y solo medimos PSNR en k=1,
      % replicamos ese valor para todas las tramas de esta combinación.
      if strcmp(C.mode,'semantic')
        first_idx = find(PSNR_list ~= 0, 1, 'first');
        if ~isempty(first_idx)
          PSNR_list(:) = PSNR_list(first_idx);
        end
      end

      % ======= CONSOLIDAR ESTA COMBINACIÓN (d, FOV, Pbg) =======
      idx = idx + 1;
      results(idx).d            = d;
      results(idx).FOV          = fov_deg;
      results(idx).Pbg          = Pbg;
      results(idx).BER_mean     = mean(BER_list);
      results(idx).SNR_dB_mean  = mean(SNR_list);
      results(idx).L_mean       = mean(L_list);
      results(idx).jitter       = std(L_list);
      results(idx).E_TX_mean    = mean(E_TX_list);
      results(idx).E_CPU_mean   = mean(E_CPU_list);
      results(idx).eta_mean     = mean(((1 - BER_list) * numel(payload_bits)) ./ (E_TX_list + E_CPU_list));
      results(idx).Ccap_mean    = mean(Ccap_list);
      results(idx).goodput_mean = mean(GOODPUT_list);
      results(idx).eta_SE_mean  = mean(ETASE_list);
      results(idx).PSNR_mean    = mean(PSNR_list);

    end
  end
end



%% 5) GUARDA RESULTADOS Y GRÁFICOS --------------------------------------
T = struct2table(results);
if C.verbose, disp('--- Resumen ---'); disp(T); end
writetable(T, fullfile(OUT.results_dir, ['results_' C.mode '.csv']));
save(fullfile(OUT.results_dir, ['results_' C.mode '.mat']), 'T','C','meta');
plot_results(T, OUT, C.mode);


% ========================================================================
% FUNCIONES LOCALES
% ========================================================================

% --- Configura todos los parámetros de simulación (sin flicker) ---------
function C = config_sim()
  fprintf('Cargando configuración de la simulación...\n');
  % Selector de modo
  C.mode = 'semantic';  % 'baseline' | 'huffman' | 'semantic'

  % Barridos
  C.d_list = [1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8]; C.FOV_list_deg = [20,30,40,60,80]; C.Pbg_list = [0.2e-3,0.5e-3,1e-3,2e-3];

  % Geometría/óptica
  C.phi_half = deg2rad(60); C.m_order = -log(2)/log(cos(C.phi_half));
  C.A = 1e-4; C.n_refr = 1.5; C.Ts = 1.0; C.phi = deg2rad(10); C.psi = deg2rad(10);

  % TX/RX/canal
  C.Pt = 0.7; C.R_resp = 0.5; C.B = 5e6; C.Rb = 1e6; C.Fs = 20e6;
  C.ISI_on = true; C.tau_isi = 2e-7;

  % Interferentes VLC 
  C.interferer_on = true; C.num_interferers = 1; C.Pint_list = [0.3 * C.Pt];
  C.interf_Rb = C.Rb; C.interf_sps = max(1, round(C.Fs/C.interf_Rb)); C.interf_Hfactor = [0.5];

  % Obstáculos
  C.obstacles.enabled = true; C.obstacles.block_probability = 0.1; C.obstacles.attenuation_dB = 15;

  % Constantes
  C.q = 1.602e-19;  % carga del electrón

  % Trama/simulación
  C.imgSize = [224,224,3]; C.Nframes = 20;  
  C.preamble_bits = 128; C.header_bits = 64; C.CRC_bits = 32; C.seed = 18003;

  % CPU/verbose
  C.cpu_power_proxy = 0.1; C.verbose = true;

  % --- Integración Python/NPY (modo semantic) ---
  C.semantic_dim = 128; 
  C.temp_dir = fullfile(pwd,'temp_files');
  C.temp_input_image_path     = fullfile(C.temp_dir,'temp_input.png');
  C.temp_latent_vector_path   = fullfile(C.temp_dir,'latent.npy');
  C.temp_latent_vector_rx_path= fullfile(C.temp_dir,'latent_rx.npy');
  C.temp_output_image_path    = fullfile(C.temp_dir,'recon.png');
  C.semantic_model_path = fullfile(pwd,'semantic_autoencoder.pth');
  C.python_script_path  = fullfile(pwd,'semantic_model.py');

  C.imagenet_dir = fullfile(pwd, 'ILSVRC2012_img_val_224'); 
end

% --- Crea carpetas de salida (por modo) ---------------------------------
function S = make_output_dirs(mode_str)
  ts = datestr(now,'yyyy-mm-dd_HHMMSS');
  S.results_dir = fullfile(pwd,'results',[ts '_' mode_str]);
  S.figures_dir = fullfile(pwd,'figures',[ts '_' mode_str]);
  if ~exist(S.results_dir,'dir'), mkdir(S.results_dir); end
  if ~exist(S.figures_dir,'dir'), mkdir(S.figures_dir); end
end

% --- Carga una imagen (CIFAR-10 .mat si existe, si no sintética) --------
% --- Carga una imagen de ImageNet val (224x224) -------------------------
function [Irgb, meta] = load_sample_image(C)
  % Metadatos básicos
  meta = struct('source','imagenet-val', 'index',1, 'filename','');

  img_dir = C.imagenet_dir;
  if ~exist(img_dir,'dir')
      error('Directorio de ImageNet no encontrado: %s', img_dir);
  end

  % Buscar archivos de imagen
  exts  = {'*.jpg','*.jpeg','*.png','*.bmp'};
  files = [];
  for e = 1:numel(exts)
      files = [files; dir(fullfile(img_dir, exts{e}))]; %#ok<AGROW>
  end
  if isempty(files)
      error('No se encontraron imágenes en %s', img_dir);
  end

  % Elegir una imagen aleatoria
  idx   = randi(numel(files));
  fname = fullfile(img_dir, files(idx).name);
  I     = imread(fname);

  % Asegurar 3 canales (RGB)
  if size(I,3) == 1
      I = repmat(I, [1 1 3]);
  end

  % Asegurar tamaño [224 x 224]
  if ~isequal(size(I,1), C.imgSize(1)) || ~isequal(size(I,2), C.imgSize(2))
      I = imresize(I, [C.imgSize(1) C.imgSize(2)]);
  end

  Irgb        = I;
  meta.index  = idx;
  meta.filename = files(idx).name;
end


% --- Convierte imagen uint8 RGB a flujo de bits (MSB-first por byte) ----
function bits = image_to_bits(Irgb)
  vec = uint8(Irgb(:));
  bits8 = de2bi(vec, 8, 'left-msb')';
  bits = logical(bits8(:)');
end

% --- Reconstruye imagen desde flujo de bits (trunca o rellena) ----------
function Irec = bits_to_image(bits, imgSize)
  Lbits = prod(imgSize)*8;
  if numel(bits) < Lbits
    bits = [bits, false(1, Lbits-numel(bits))];
  else
    bits = bits(1:Lbits);
  end
  B = reshape(bits, 8, [])';
  bytes = uint8(bi2de(B,'left-msb'));
  Irec = reshape(bytes, imgSize);
end

% --- Modulación OOK NRZ con potencia media ≈ C.Pt ----------------------
function tx_wave = modulate_ook(bits, C)
  sps = round(C.Fs/C.Rb);
  sym = double(bits);
  tx_unscaled = kron(sym, ones(1,sps));
  p1 = max(mean(sym), 1e-9);       % proporción de unos
  amp = C.Pt / p1;                 % cumplir potencia media
  tx_wave = tx_unscaled * amp;
end

% --- Canal LOS + interferentes + ISI + shot noise -----------------------
function [rx_current, Pr, SNR_linear, Hdc] = channel_warehouse(tx_wave, C, d, Pbg)
  Ns = numel(tx_wave);
  % Ganancia DC (LOS)
  g = (abs(C.psi) <= C.FOV) * C.gain_conc;
  Hdc = ((C.m_order + 1)*C.A/(2*pi*d^2)) * (cos(C.phi)^C.m_order) * C.Ts * g * cos(C.psi);
  % Bloqueos
  if C.obstacles.enabled && rand()<C.obstacles.block_probability
    Hdc = Hdc * 10^(-C.obstacles.attenuation_dB/10);
  end
  % Corrientes
  i_sig = C.R_resp * (Hdc * tx_wave);
  i_bg  = C.R_resp * Pbg;  % solo DC (sin flicker)
  i_int = zeros(1,Ns);
  if C.interferer_on && C.num_interferers>0
    for ii=1:C.num_interferers
      bits_i = randi([0 1], 1, ceil(Ns/C.interf_sps));
      wave_i = kron(double(bits_i), ones(1,C.interf_sps)); wave_i = wave_i(1:Ns);
      tx_i   = wave_i * (C.Pint_list(min(ii,end)));      % pico
      H_i    = Hdc * C.interf_Hfactor(min(ii,end));
      i_int  = i_int + C.R_resp * (H_i * tx_i);
    end
  end
  % ISI
  i_pre = i_sig + i_int + i_bg;
  if C.ISI_on
    alpha = exp(-1/(C.Fs*max(C.tau_isi,eps))); b=(1-alpha); a=[1 -alpha]; i_f = filter(b,a,i_pre);
  else
    i_f = i_pre;
  end
  % Shot noise
  Pr_sig_avg   = Hdc * mean(tx_wave);
  Pr_total_avg = Pr_sig_avg + Pbg;
  sig_shot     = sqrt(2 * C.q * C.R_resp * max(Pr_total_avg,0) * C.B);
  n_shot       = sig_shot * randn(1,Ns);
  rx_current   = i_f + n_shot;
  % SNR
  if C.ISI_on, i_sig_f = filter(b,a,i_sig); else, i_sig_f = i_sig; end
  Psig = var(i_sig_f); Pnoi = var(rx_current - i_sig_f);
  SNR_linear = Psig / max(Pnoi,1e-15);
  Pr = Pr_sig_avg;
end

% --- Demodulación por integración + umbral (preamble 1010...) ----------
function [bits_hat, L_tx_bits, L_proc] = demod_and_decode(rx_current, C, sps, preamble_len, Hdc)
  Nbits = floor(length(rx_current)/sps);
  if Nbits==0, bits_hat=false(1,0); L_tx_bits=0; L_proc=0; return; end
  rx_mat = reshape(rx_current(1:Nbits*sps), sps, Nbits);
  y = mean(rx_mat,1);
  % Umbral con preámbulo alternado
  Np = min(preamble_len, Nbits); if mod(Np,2)~=0, Np = Np-1; end
  if Np>0
    mu1 = mean(y(1:2:Np)); mu0 = mean(y(2:2:Np)); thr = 0.5*(mu0+mu1);
  else
    thr = C.R_resp * Hdc * C.Pt / 2;  % fallback conservador
  end
  bits_hat   = y > thr;
  L_tx_bits  = Nbits;                       % bits emitidos
  L_proc     = (length(rx_current)/C.Fs) * 1e-5;  % proxy CPU RX
end

% --- Métricas (BER, SNR, latencia, energías, capacidad) -----------------
% --- Métricas (BER, SNR, latencia, energías, capacidad, goodput, eff. espectral)
function M = calculate_metrics(ref_bits, rx_bits, SNR_lin, L_tx, L_proc, C, t_enc, t_dec)
  % N = número de bits relevantes (información + lo que estés midiendo)
  N = min(numel(ref_bits), numel(rx_bits));

  % BER
  err = sum(xor(ref_bits(1:N), rx_bits(1:N)));
  BER = err / max(N,1);

  % Capacidad teórica (Shannon) [bit/s]
  Ccap = C.B * log2(1 + SNR_lin);

  % Latencia total (segundos): TX + procesamiento (RX + encoder + decoder)
  L_total = L_tx + L_proc + t_enc + t_dec;

  % Energía transmisión (30% eficiencia electro-óptica)
  E_TX = (C.Pt / 0.3) * L_tx;

  % Energía CPU (todo el tiempo de procesado)
  E_CPU = (L_proc + t_enc + t_dec) * C.cpu_power_proxy;

  % Goodput [bit/s]: bits útiles entregados correctamente por segundo
  % (aproximamos como (1-BER)*N / L_total)
  if L_total > 0
      goodput = (1 - BER) * N / L_total;
  else
      goodput = 0;
  end

  % Eficiencia espectral útil [bit/s/Hz]
  eta_SE = goodput / C.B;

  % Struct de salida
  M = struct( ...
      'BER',      BER, ...
      'SNR',      SNR_lin, ...
      'C',        Ccap, ...
      'L_total',  L_total, ...
      'E_TX',     E_TX, ...
      'E_CPU',    E_CPU, ...
      'goodput',  goodput, ...
      'eta_SE',   eta_SE);
end


% --- Huffman: codificar bits por bytes ----------------------------------
function [encoded_bits, dict] = huffman_encode_payload(payload_bits)
  B = reshape(payload_bits, 8, [])';
  symbols = uint8(bi2de(B,'left-msb'));
  % Histograma con suavizado (evita probs cero)
  h = histcounts(double(symbols), 0:256); p = h + 1; p = p / sum(p);
  dict = huffmandict(0:255, p);
  encoded_stream = huffmanenco(double(symbols), dict);
  encoded_bits = logical(encoded_stream(:)');
end

% --- Huffman: decodificar a bits del tamaño original --------------------
function decoded_bits = huffman_decode_payload(encoded_bits, dict, original_num_bits)
  decoded_symbols = huffmandeco(double(encoded_bits(:)), dict);
  decoded_bits_matrix = de2bi(uint8(decoded_symbols), 8, 'left-msb')';
  decoded_bits = logical(decoded_bits_matrix(:)');
  % Ajuste de longitud
  if numel(decoded_bits) > original_num_bits
    decoded_bits = decoded_bits(1:original_num_bits);
  elseif numel(decoded_bits) < original_num_bits
    decoded_bits(end+1:original_num_bits) = false;
  end
end

% --- Convierte vector single → bits (32 bps, MSB-first por byte) --------
function bits = float_vector_to_bits(x)
  x = single(x(:));
  bytes = typecast(x,'uint8');
  b8 = de2bi(bytes, 8, 'left-msb')';
  bits = logical(b8(:)');
end

% --- Convierte bits → vector single (32 bps, MSB-first por byte) --------
function x = bits_to_float_vector(bits)
  if mod(numel(bits),8)~=0
    bits = [bits, false(1, 8 - mod(numel(bits),8))];
  end
  B = reshape(bits, 8, [])';
  bytes = uint8(bi2de(B,'left-msb'));
  x = typecast(bytes,'single');
end

% --- Slice seguro de bits (respeta límites) -----------------------------
function v = safe_slice(b, i1, i2)
  n = numel(b); i1 = max(1,i1); i2 = min(n,i2);
  if i2<i1, v = false(1,0); else, v = b(i1:i2); end
end

% --- Guarda reconstrucción (baseline/huffman) ---------------------------
function reconstruct_and_save_sample_image(rx_payload_bits, C, OUT, d, fov_deg, Pbg)
  Irec = bits_to_image(rx_payload_bits, C.imgSize);
  fn = sprintf('recon_d%.1f_fov%d_pbg%.1f.png', d, fov_deg, Pbg*1e3);
  imwrite(Irec, fullfile(OUT.figures_dir, fn));
end

% --- Lee PNG si existe, si no devuelve negro ----------------------------
function I = safe_read_png(path, imgSize)
  try
    I = imread(path); %#ok<*IMREAD>
    if ~isequal(size(I), imgSize), I = imresize(I, [imgSize(1) imgSize(2)]); end
  catch
    I = zeros(imgSize,'uint8');
  end
end

% --- Plots: BER/SNR/Eficiencia vs distancia ----------------------------
% --- Plots: BER / SNR / Energía / Capacidad / Goodput / EtaSE / PSNR ---
function plot_results(T, OUT, mode_str)

  % Etiquetas de grupo por combinación (FOV, Pbg)
  groups = strcat('FOV=', string(T.FOV), ', Pbg=', string(T.Pbg));

  % === BER vs d =========================================================
  figure('Name', ['BER vs d (' mode_str ')']);
  gscatter(T.d, T.BER_mean, groups);
  set(gca,'YScale','log'); grid on;
  xlabel('Distancia [m]');
  ylabel('BER promedio');
  title(['BER vs Distancia (' mode_str ')']);
  legend('Location','best');
  saveas(gcf, fullfile(OUT.figures_dir,'BER_vs_d.png'));

  % === SNR vs d =========================================================
  figure('Name', ['SNR vs d (' mode_str ')']);
  gscatter(T.d, T.SNR_dB_mean, groups);
  grid on;
  xlabel('Distancia [m]');
  ylabel('SNR promedio [dB]');
  title(['SNR vs Distancia (' mode_str ')']);
  legend('Location','best');
  saveas(gcf, fullfile(OUT.figures_dir,'SNR_vs_d.png'));

  % === Eficiencia Energética (bits/J) vs d ==============================
  figure('Name', ['Eficiencia Energética vs d (' mode_str ')']);
  gscatter(T.d, T.eta_mean, groups);
  grid on;
  xlabel('Distancia [m]');
  ylabel('Eficiencia Energética [bits/J]');
  title(['Eficiencia vs Distancia (' mode_str ')']);
  legend('Location','best');
  saveas(gcf, fullfile(OUT.figures_dir,'Eta_vs_d.png'));

  % === Capacidad Teórica (Shannon) vs d ================================
  if ismember('Ccap_mean', T.Properties.VariableNames)
      figure('Name', ['Capacidad teórica vs d (' mode_str ')']);
      gscatter(T.d, T.Ccap_mean, groups);
      grid on;
      xlabel('Distancia [m]');
      ylabel('Capacidad C_{cap} [bit/s]');
      title(['Capacidad Teórica vs Distancia (' mode_str ')']);
      legend('Location','best');
      saveas(gcf, fullfile(OUT.figures_dir,'Ccap_vs_d.png'));
  end

  % === Goodput vs d =====================================================
  if ismember('goodput_mean', T.Properties.VariableNames)
      figure('Name', ['Goodput vs d (' mode_str ')']);
      gscatter(T.d, T.goodput_mean, groups);
      grid on;
      xlabel('Distancia [m]');
      ylabel('Goodput medio [bit/s]');
      title(['Goodput vs Distancia (' mode_str ')']);
      legend('Location','best');
      saveas(gcf, fullfile(OUT.figures_dir,'Goodput_vs_d.png'));
  end

  % === Eficiencia espectral útil vs d ===================================
  if ismember('eta_SE_mean', T.Properties.VariableNames)
      figure('Name', ['Eficiencia Espectral vs d (' mode_str ')']);
      gscatter(T.d, T.eta_SE_mean, groups);
      grid on;
      xlabel('Distancia [m]');
      ylabel('Eficiencia Espectral [bit/s/Hz]');
      title(['Eficiencia Espectral vs Distancia (' mode_str ')']);
      legend('Location','best');
      saveas(gcf, fullfile(OUT.figures_dir,'EtaSE_vs_d.png'));
  end

  % === PSNR vs d (si está disponible) ===================================
  if ismember('PSNR_mean', T.Properties.VariableNames)
      % Algunos valores pueden ser Inf si las imágenes son idénticas;
      % podemos dejarlos o limitar el eje Y si molesta.
      figure('Name', ['PSNR vs d (' mode_str ')']);
      gscatter(T.d, T.PSNR_mean, groups);
      grid on;
      xlabel('Distancia [m]');
      ylabel('PSNR medio [dB]');
      title(['PSNR vs Distancia (' mode_str ')']);
      legend('Location','best');
      saveas(gcf, fullfile(OUT.figures_dir,'PSNR_vs_d.png'));
  end

end


% --- PSNR entre dos imágenes uint8 del mismo tamaño ---------------------
function val = compute_psnr(Iref, Irec)
  Iref = double(Iref);
  Irec = double(Irec);

  mse = mean( (Iref(:) - Irec(:)).^2 );
  if mse == 0
      val = Inf;  % imágenes idénticas
  else
      MAXI = 255; % rango de uint8
      val = 10 * log10( (MAXI^2) / mse );
  end
end


% --- Wrappers NPY (npy-matlab) -----------------------------------------
function A = read_npy_wrapper(filename)
  if ~exist('readNPY.m','file')
    error('No se encontró readNPY.m en el path. Agrega npy-matlab.');
  end
  A = readNPY(filename);
end

function write_npy_wrapper(A, filename)
  if ~exist('writeNPY.m','file')
    error('No se encontró writeNPY.m en el path. Agrega npy-matlab.');
  end
  writeNPY(A, filename);
end
