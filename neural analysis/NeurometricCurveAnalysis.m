%% Neurometric curve analysis
%% load data
load(tem_NeuronSum(ss_id).name);
PSTH_All = [];
base_win = [-1,0];

for id_neuron = 1:size(NeuronSum_All,1)
    
    psth = NeuronSum_All{id_neuron,1};
    psth_time = NeuronSum_All{id_neuron,2};
    psth_cue2nd = NeuronSum_All{id_neuron,3};
    psth_time_cue2nd = NeuronSum_All{id_neuron,4};
    
    session_id = NeuronSum_All{id_neuron,7};
    session_name = NeuronSum_All{id_neuron,8};
    CueInterval = NeuronSum_All{id_neuron,9};
    Outcomes = NeuronSum_All{id_neuron,10};
    Choices = NeuronSum_All{id_neuron,11};
    TrialTypes = NeuronSum_All{id_neuron,12};
    disp(['Processing session: ', num2str(session_id),'; unit', num2str(id_neuron)]);
    
    %% normalization
    base0 = psth(:, psth_time>base_win(1) & psth_time<base_win(2));
    base = mean(base0,2);
    base_mean = mean(base);
    base_std = std(base);
    if base_std~=0
        psth = (psth - base_mean)./base_std;
        psth_cue2nd = (psth_cue2nd - base_mean)./base_std;
    else
        psth = psth - base_mean;
        psth_cue2nd = (psth_cue2nd - base_mean);
        warning('The baseline firing is 0!');
    end
    
    for ii=1:size(psth,1)
        tt_sel = (psth_time>=CueInterval(ii)-0.5 & psth_time<=CueInterval(ii));
        PSTH_All(id_neuron,ii) = mean(psth(ii, tt_sel));
    end
    
end

%%
[nNeurons, nTrials] = size(PSTH_All);
[coeff, pc_score, ~, ~, explained] = pca(PSTH_All', 'NumComponents', 10);

% Extract mean firing rates at offset window for each trial
X = PSTH_All';  % trials x neurons

mu1 = mean(X(Choices==1 & CueInterval==CueInterval_type(1),:),1); % short
mu2 = mean(X(Choices==2 & CueInterval==CueInterval_type(8),:),1); % long

S1 = cov(X(Choices==1,:));
S2 = cov(X(Choices==2,:));
Sw = S1 + S2;

% Fisher LDA vector
w = Sw \ (mu2 - mu1)'; % direction vector (neuron x 1)

% Decision threshold is at mean of projected training data
proj = X * w;
% thr = mean([mean(proj_train(Choices==1)), mean(proj_train(Choices==2))]);
thr = mean([mean(proj(Choices==1 & CueInterval==CueInterval_type(1))), mean(proj(Choices==2 & CueInterval==CueInterval_type(8)))]);
neurometric = proj > thr; % 1=long, 0=short

%% Projection 2 (ordinate): PC1 in null space of w
% Remove mean for PCA
X_centered = X - mean(X,1);

% Remove component along w
w_unit = w / norm(w);
X_null = X_centered - (X_centered * w_unit) * w_unit';  % project out LDA axis

% PCA on null space
[coeff, score, ~] = pca(X_null);

proj2 = score(:,1); % first PC in null space of w

%%
% For each interval, calculate P(long) for neural (neurometric) and behavior (psychometric)
P_long_neurometric = arrayfun(@(ival) mean(neurometric(CueInterval==ival)), CueInterval_type);
P_long_psychometric = arrayfun(@(ival) mean(Choices(CueInterval==ival)-1), CueInterval_type);

%%
figure('Position', [200 200 400 350]); hold on;

% 1. Get unique CueIntervals and set colors
intervals = unique(CueInterval);
nInt = length(intervals);
% pl_color = linspecer(nInt,'sequential');
pl_color = colormap_XiaoLab(1, 8);

% 2. Scatter, colored by interval
for i = 1:nInt
    idx = CueInterval == intervals(i);
    scatter(proj(idx), proj2(idx,1), 48, pl_color(i,:), 'filled');
end

% 3. Solid black vertical line at threshold
xline(thr, 'k', 'LineWidth', 3);

% 4. Axes style
set(gca, 'FontSize', 16, 'LineWidth', 1.2)
xlabel('Projection 1');
ylabel('Projection 2');

% 5. Custom colorbar for stimulus intervals
colormap(pl_color);
cb = colorbar('Ticks', linspace(0.5/nInt, 1-0.5/nInt, nInt), ...
    'TickLabels', arrayfun(@(x) sprintf('%.2f s', x), intervals, 'UniformOutput', false));
cb.Label.String = 'Stimulus:';

box off; axis square; hold off
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 16);
