%% dPCA data analysis
%% load data
load('neuron_collection_sess.mat')

%% prepare data for dPCA
interval_group = {[1,2],3,4,5,6,[7,8]};
choice_type = [1,2];

neuron_num = arrayfun(@(x) size(neuron_collection_sess{x,1},1), 1:size(neuron_collection_sess,1));
neuron_num_all = sum(neuron_num);

trialNum = zeros(neuron_num_all, length(interval_group), length(choice_type));
sessID = zeros(neuron_num_all,1);

nn_id = 1;
for session_id = 1:size(neuron_collection_sess,1)
    sub_psth_all = neuron_collection_sess{session_id,1};
    Behavior = neuron_collection_sess{session_id,2}; % [TrialTypes, Choices, Outcomes, CueInterval]
    Outcomes = Behavior(:,3);
    CueInterval = Behavior(:,4);  stimulus = (CueInterval-1.5)/1.5;
    Choices = Behavior(:,2);  choices = Choices-1.5;
    
    for kk=1:size(sub_psth_all,1)
        for ii=1:length(interval_group)
            for jj=1:length(choice_type)
                sub_sel = ismember(CueInterval,CueInterval_type(interval_group{ii})) & (Choices==choice_type(jj));
                trialNum(nn_id, ii, jj) = sum(sub_sel);
            end
        end
        sessID(nn_id,1) = session_id;
        nn_id = nn_id+1;
    end
end

E = max(trialNum(:)); % maximal number of trial repetitions

T = size(sub_psth_all,3); % number of time points
firingRates = nan(neuron_num_all, length(interval_group), length(choice_type), T, E);
firingRates_zs = nan(neuron_num_all, length(interval_group), length(choice_type), T, E);
firingRates_zsAll = [];

t_bin = mean(diff(tt1));
marker1 = find(tt1==tt1_zero);
marker2 = find(tt2==tt2_zero);
marker3 = find(tt3==tt3_zero);
markers = [marker1, length(tt1)+marker2, length(tt1)+length(tt2)+marker3];
time_marker = [ones(1, length(tt1)),2*ones(1, length(tt2)),3*ones(1, length(tt3))];
time = [tt1,tt2,tt3];

nn_id = 1;
for session_id = 1:size(neuron_collection_sess,1)
    sub_psth_all = neuron_collection_sess{session_id,1};
    Behavior = neuron_collection_sess{session_id,2}; % [TrialTypes, Choices, Outcomes, CueInterval]
    Outcomes = Behavior(:,3);
    CueInterval = Behavior(:,4);  stimulus = (CueInterval-1.5)/1.5;
    Choices = Behavior(:,2);  choices = Choices-1.5;
    
    for kk=1:size(sub_psth_all,1)
        sub_psth = squeeze(sub_psth_all(kk,:,:));
        
        base = sub_psth(:, time<0);
        base = mean(base,2);
        base_mean = mean(base);
        base_std = std(base);
        % z-score of firingRates
        if base_std~=0
            sub_psth_zs = (sub_psth - base_mean)./base_std;
        else
            sub_psth_zs = sub_psth - base_mean;
        end
        
        for ii=1:length(interval_group)
            for jj=1:length(choice_type)
                sub_sel = ismember(CueInterval,CueInterval_type(interval_group{ii})) & (Choices==choice_type(jj));
                if sum(sub_sel)>0
                    firingRates_zs(nn_id,ii,jj,:,1:sum(sub_sel)) = sub_psth_zs(sub_sel,:)';
                    firingRates(nn_id,ii,jj,:,1:sum(sub_sel)) = sub_psth(sub_sel,:)';
                end
            end
        end
        
        firingRates_zsAll{nn_id,1} = sub_psth_zs;
        firingRates_zsAll{nn_id,2} = Behavior;
        
        disp(['Processing session: ', num2str(session_id),'; unit', num2str(nn_id)]);
        nn_id = nn_id+1;
    end
end

%%
% computing PSTHs
firingRatesAverage = nanmean(firingRates_zs, 5);

% Time events of interest (e.g. stimulus onset/offset, cues etc.)
timeEvents = time(markers); % They are marked on the plots with vertical lines

%% Define parameter grouping
% *** Don't change this if you don't know what you are doing! ***
% firingRates array has [N S D T E] size; herewe ignore the 1st dimension 
% (neurons), i.e. we have the following parameters:
%    1 - stimulus 
%    2 - decision
%    3 - time
% There are three pairwise interactions:
%    [1 3] - stimulus/time interaction
%    [2 3] - decision/time interaction
%    [1 2] - stimulus/decision interaction
% And one three-way interaction:
%    [1 2 3] - rest
% As explained in the eLife paper, we group stimulus with stimulus/time interaction etc.:

combinedParams = {{1, [1 3]}, {2, [2 3]}, {3}, {[1 2], [1 2 3]}};
margNames = {'Stimulus', 'Decision', 'Condition-independent', 'S/D Interaction'};
% margColours = [23 100 171; 187 20 25; 150 150 150; 114 97 171]/256;
margColours = linspecer(8,'sequential');

% For two parameters (e.g. stimulus and time, but no decision), we would have
% firingRates array of [N S T E] size (one dimension less, and only the following
% possible marginalizations:
%    1 - stimulus
%    2 - time
%    [1 2] - stimulus/time interaction
% They could be grouped as follows: 
%    combinedParams = {{1, [1 2]}, {2}};

% check consistency between trialNum and firingRates
for n = 1:size(firingRates,1)
    for s = 1:size(firingRates,2)
        for d = 1:size(firingRates,3)
            assert(isempty(find(isnan(firingRates(n,s,d,:,1:trialNum(n,s,d))), 1)), 'Something is wrong!')
        end
    end
end

%% dPCA without regularization and ignoring noise covariance
% This is the core function.
% W is the decoder, V is the encoder (ordered by explained variance),
% whichMarg is an array that tells you which component comes from which marginalization
tic
[W,V,whichMarg] = dpca(firingRatesAverage, 20, ...
    'combinedParams', combinedParams);
toc

explVar = dpca_explainedVariance(firingRatesAverage, W, V, ...
    'combinedParams', combinedParams);

numCompToShow = 20;
Z_all = nan(size(firingRatesAverage,2),size(firingRatesAverage,3),size(firingRatesAverage,4),numCompToShow);
for ii=1:size(firingRatesAverage,2)
    for jj=1:size(firingRatesAverage,3)
        temp_fr = squeeze(firingRatesAverage(:,ii,jj,:));
        if isnan(mean(temp_fr(:)))
            warning(['Nan for ii=',num2str(ii),', jj=',num2str(jj)]);
        end
        Z_all(ii,jj,:,:) = temp_fr'*W;
    end
end

LineStyles = {'-', '--'};
figure('Position',[200,200,900,500])

for m=1:numCompToShow
    subplot(4,6,m)
    hold on
    for ii=1:size(firingRatesAverage,2)
        for jj=1:2
            sub_Z = squeeze(Z_all(ii,jj,:,m))';
            if any(isnan(sub_Z))
                warning(['Nan for ii=',num2str(ii),', jj=',num2str(jj)]);
            end
            plot(time, sub_Z, LineStyles{jj} , 'Color', margColours(ii,:), 'LineWidth',1);
        end
    end
    xline(timeEvents,'k--');
    title(['PC',num2str(m),'; exVar = ', num2str(explVar.componentVar(m))],'FontSize',8)
end

%%
explVar = dpca_explainedVariance(firingRatesAverage, W, V, ...
    'combinedParams', combinedParams);

dpca_plot(firingRatesAverage, W, V, @dpca_plot_default, ...
    'explainedVar', explVar, ...
    'marginalizationNames', margNames, ...
    'marginalizationColours', margColours, ...
    'whichMarg', whichMarg,                 ...
    'time', time,                        ...
    'timeEvents', timeEvents,               ...
    'timeMarginalization', 3, ...
    'legendSubplot', 16);

%%
compoenent_interval = 20;
compoenet_choice = 2;
weight_TDR = W(:,[compoenent_interval, compoenet_choice]);

% LineColours = linspecer(8,'sequential');
LineColours = colormap_XiaoLab(1, 8);
ChoiceColours = [0 0 1; 1 0 0];
LineStyles = {'-', '--'};

psth_choice_correct = [];
psth_choice_error = [];
psth_interval_correct = [];

for nn_id = 1:size(firingRates_zsAll,1)
    sub_psth_all = firingRates_zsAll{nn_id,1};
    Behavior = firingRates_zsAll{nn_id,2}; % [TrialTypes, Choices, Outcomes, CueInterval]
    Outcomes = Behavior(:,3);
    CueInterval = Behavior(:,4);
    Choices = Behavior(:,2);
    
    % sorted by choice
    for jj=1:length(choice_type)
        sub_sel = (Choices==choice_type(jj) & Outcomes==1);
        sub_psth = sub_psth_all(sub_sel,:);
        psth_choice_correct(nn_id,jj,:) = mean(sub_psth,1);
        
        sub_sel = (Choices==choice_type(jj) & Outcomes==0);
        sub_psth = sub_psth_all(sub_sel,:);
        psth_choice_error(nn_id,jj,:) = mean(sub_psth,1);
    end

    % sorted by intervals
    for ii=1:length(CueInterval_type)
        sub_sel = (CueInterval==CueInterval_type(ii) & Outcomes==1);
        sub_psth = sub_psth_all(sub_sel,:);
        psth_interval_correct(nn_id,ii,:) = mean(sub_psth,1);
    end
    
    disp(['Processing unit: ', num2str(nn_id)]);
end

%%
time_all = {tt1, tt2, tt3};

whiteline_tt = [mean([tt1(end), tt2(1)]), mean([tt2(end), tt3(1)])];

figure('Position', [200,200,900,500]);
    
% sorted by choices
subplot(2,3,1); hold on;
for jj = 1:length(choice_type)
    traj = weight_TDR'*(squeeze(psth_choice_correct(:,jj,:)));
    plot(traj(1, :), traj(2, :), '-', 'Color', LineColours(jj,:), 'LineWidth', 2);
    
    traj = weight_TDR'*(squeeze(psth_choice_error(:,jj,:)));
    plot(traj(1, :), traj(2, :), '--', 'Color', LineColours(jj,:), 'LineWidth', 2);
end

xlabel('Interval axis'); ylabel('Choice axis');
title('By choice')
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');

subplot(2,3,2); hold on;
for jj = 1:length(choice_type)
    traj = weight_TDR'*(squeeze(psth_choice_correct(:,jj,:)));
    plot_dashed(time_all, traj(2, :), LineColours(jj,:), 2);
end
xline(timeEvents,'k--');
xlabel('Time (s)'); ylabel('Choice axis');
title('Correct trials')
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');

subplot(2,3,3); hold on;
for jj = 1:length(choice_type)
    traj = weight_TDR'*(squeeze(psth_choice_error(:,jj,:)));
    plot_dashed(time_all, traj(2, :), LineColours(jj,:), 2);
end
xline(timeEvents,'k--');
xlabel('Time (s)'); ylabel('Choice axis');
title('Error trials')
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');

% sorted by intervals
subplot(2,3,4); hold on;
for ii = 1:length(CueInterval_type)
    traj = weight_TDR'*(squeeze(psth_interval_correct(:,ii,:)));
    plot(traj(1, :), traj(2, :), '-', 'Color', LineColours(ii,:), 'LineWidth', 2);
end
xlabel('Interval axis'); ylabel('Choice axis');
title('By intervals')
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');

subplot(2,3,5); hold on;
for ii = 1:length(CueInterval_type)
    traj = weight_TDR'*(squeeze(psth_interval_correct(:,ii,:)));
    plot_dashed(time_all, traj(1, :), LineColours(ii,:), 2);
end
xline(timeEvents,'k--');
xlabel('Time (s)'); ylabel('Interval axis');
title('Correct trials')
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
