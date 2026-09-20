%% Bayes decoding
%% calculate mean and variance
load('NeuronSum_All_FR50ms.mat');

dt_ms = 50; % ms
sigma_ms = 50; % ms
trial_num = 200;

N = size(NeuronSum_All, 1);
mu = [];
vr = [];

tic;
for neuron_id = 1:N
    sub_psth0 = NeuronSum_All{neuron_id,1};
    sub_psth = sub_psth0(:, psth_time>=0 & psth_time<=1.38);
    idx_middle = round(size(sub_psth,1)/2);
    idx_test = randsample(size(sub_psth,1),idx_middle);
    idx_train = setdiff([1:size(sub_psth,1)]', idx_test);
    psth_test = sub_psth(idx_test,:);
    PSTH{neuron_id,1} = psth_test;
    psth_train = sub_psth(idx_train,:);
        
    sub_psth0 = NeuronSum_All{neuron_id,2};
    sub_psth = sub_psth0(:, psth_time>=0 & psth_time<=1.38);
    idx_middle = round(size(sub_psth,1)/2);
    idx_test = randsample(size(sub_psth,1),idx_middle);
    idx_train = setdiff([1:size(sub_psth,1)]', idx_test);
    psth_test = sub_psth(idx_test,:);
    PSTH{neuron_id,2} = psth_test;
    psth_train = sub_psth(idx_train,:); 
    
    sub_psth0 = NeuronSum_All{neuron_id,5};
    sub_psth = sub_psth0(:, psth_time>=0 & psth_time<=2.4);
    PSTH{neuron_id,3} = sub_psth;
    
    mu(neuron_id,:) = mean(sub_psth, 1);
    vr(neuron_id,:) = var(sub_psth, 0, 1);
end

%% Construct pseudo-population activity
PSTH_Pseudo1 = [];
for ii_trial = 1:trial_num
    for ii=1:N
        trial_idx = randsample(size(PSTH{ii,1},1), 1);
        PSTH_Pseudo1(ii,:,ii_trial) = PSTH{ii,1}(trial_idx,:);
    end
end

PSTH_Pseudo2 = [];
for ii_trial = 1:trial_num
    for ii=1:N
        trial_idx = randsample(size(PSTH{ii,2},1), 1);
        PSTH_Pseudo2(ii,:,ii_trial) = PSTH{ii,2}(trial_idx,:);
    end
end

%% Parameters (for interval 1.38 s)
var_floor = 0.4; % 0.1
vr = max(vr, var_floor);

% precompute Gaussian constants: -0.5*log(2*pi*sigma^2)
gauss_const = -0.5 * log(2*pi*vr);      % [N x B]
inv_var     = 1 ./ vr;                  % [N x B]

B = size(mu, 2);
prior = ones(1, B, 'single') / B;           % uniform

%% Interval: (correct trials)
Kte = size(PSTH_Pseudo1,3);
T = size(PSTH_Pseudo1,2);

post = zeros(B, T, Kte, 'single');
map_bin = zeros(T, Kte, 'uint16');

PSTH_All = PSTH_Pseudo1;
tic;
for kk = 1:Kte

    % counts -> rate (Hz) + smoothing
    R = PSTH_All(:, :, kk);  % [N x B] Hz
    % R = max(R, 0.1);  % tiny floor

    % Decode each real time bin τ independently:
    % For the population vector r(τ) (size [N x 1]),
    % compute log p(r(τ) | t_b) for all candidate decoded bins b.
    % Using Gaussian likelihood and naïve product across neurons.
    for tau = 1:T
        r_tau = double(R(:, tau));               % [N x 1]

        % Expand to [N x B]: compare r_tau to mu(:, b) for all b at once
        dif = r_tau - double(mu);                % implicit bsxfun
        ll  = sum(gauss_const - 0.5 * (dif.^2) .* inv_var, 1); % [1 x B]
        ll  = single(ll);

        % add log-prior
        logp = ll + log(single(prior));          % [1 x B]

        % normalize to posterior over decoded time bins
        % log-sum-exp
        m = max(logp);
        p = exp(logp - m);
        p = p / sum(p);

        post(:, tau, kk) = p(:);
        [~, b_hat] = max(p);
        map_bin(tau, kk) = uint16(b_hat);
        
        elapsedTime = toc;
        fprintf('Running trial number %d, bin %d (time: %.2f s)\n',kk, tau, elapsedTime);
    end
end

out1 = struct();
out1.post    = post;                              % [B x B x Ktest]
out1.map_bin = map_bin;                           % [B x Ktest]
out1.map_ms  = (double(map_bin) - 0.5) * dt_ms;   % center-of-bin in ms
% Optional: return raw ll if you want; comment to save memory
% out.ll      = ll_all;

%% Interval: (error trials)
Kte = size(PSTH_Pseudo1,3);
T = size(PSTH_Pseudo1,2);

post = zeros(B, T, Kte, 'single');
map_bin = zeros(T, Kte, 'uint16');

PSTH_All = PSTH_Pseudo2;
tic;
for kk = 1:Kte

    % counts -> rate (Hz) + smoothing
    R = PSTH_All(:, :, kk);  % [N x B] Hz
    % R = max(R, 0.1);  % tiny floor

    % Decode each real time bin τ independently:
    % For the population vector r(τ) (size [N x 1]),
    % compute log p(r(τ) | t_b) for all candidate decoded bins b.
    % Using Gaussian likelihood and naïve product across neurons.
    for tau = 1:T
        r_tau = double(R(:, tau));               % [N x 1]

        % Expand to [N x B]: compare r_tau to mu(:, b) for all b at once
        dif = r_tau - double(mu);                % implicit bsxfun
        ll  = sum(gauss_const - 0.5 * (dif.^2) .* inv_var, 1); % [1 x B]
        ll  = single(ll);

        % add log-prior
        logp = ll + log(single(prior));          % [1 x B]

        % normalize to posterior over decoded time bins
        % log-sum-exp
        m = max(logp);
        p = exp(logp - m);
        p = p / sum(p);

        post(:, tau, kk) = p(:);
        [~, b_hat] = max(p);
        map_bin(tau, kk) = uint16(b_hat);
        
        elapsedTime = toc;
        fprintf('Running trial number %d, bin %d (time: %.2f s)\n',kk, tau, elapsedTime);
    end
end

out2 = struct();
out2.post    = post;                              % [B x B x Ktest]
out2.map_bin = map_bin;                           % [B x Ktest]
out2.map_ms  = (double(map_bin) - 0.5) * dt_ms;   % center-of-bin in ms
% Optional: return raw ll if you want; comment to save memory
% out.ll      = ll_all;

%%
mapms_all = [];

mapms_all{1,1} = out1.map_ms';
mapms_all{2,1} = out2.map_ms';

figure('Position', [200, 200, 300, 300]);
hold on

mapms1 = mapms_all{1,1}/1000;
mapms2 = mapms_all{2,1}/1000;
t_ms = (0:(size(mapms1,2))-1) * dt_ms/1000;

y1 = mean(mapms1, 1);
y_sem1 = std(mapms1,[],1)/sqrt(size(mapms1,1));
y2 = mean(mapms2, 1);
y_sem2 = std(mapms2,[],1)/sqrt(size(mapms2,1));

AreaPlot(t_ms,y1,y_sem1,'b');
AreaPlot(t_ms,y2,y_sem2,'r');

plot(t_ms, t_ms, 'k--', 'LineWidth', 1.5); % axis tight equal;
xlabel('Real time (s)'); ylabel('MAP decoded time (s)');
xlim([0, 1.38]);
set(gca, 'xtick', 0:0.4:1.2)
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'box','off');
