%% Matlab code for PA simulation
clear,clc; close all

%% load data
load('data/pseudo_population_params.mat')
load('data/time.mat')
load('data/sample_freq.mat');
CueInterval_type = [0.6, 1.05, 1.26, 1.38, 1.62, 1.74, 1.95, 2.4];

pl_color = [0.129400000000000	0.400000000000000	0.674500000000000
    0.262700000000000	0.576500000000000	0.764700000000000
    0.572500000000000	0.772500000000000	0.870600000000000
    0.819600000000000	0.898000000000000	0.941200000000000
    0.992200000000000	0.858800000000000	0.780400000000000
    0.956900000000000	0.647100000000000	0.509800000000000
    0.839200000000000	0.376500000000000	0.302000000000000
    0.698000000000000	0.0941000000000000	0.168600000000000];

%%
PSTH_All = [];
scale_factor1 = 1.2;
scale_factor2 = 0.8;
rng(2025);

for sessionID = 1:size(params,1) 
    
    %% 
    sample_freq0 = sample_freq(sessionID,:);
    
    sample_num = round(sample_freq0*2000);
    trial_number = sum(sample_num);
    
    pseduo_id = [];
    for k=1:length(sample_num)
        pseduo_id = [pseduo_id; k*ones(sample_num(k),1)];
    end
      
    %% Modelling    
    PSTH = zeros(trial_number,length(time));
    PSTH_fast = zeros(trial_number,length(time));
    PSTH_slow = zeros(trial_number,length(time));
    CueInterval = nan(1,trial_number);
    Choices = nan(1,trial_number);
    Outcome = zeros(1,trial_number);
    NeuronID = nan(1,trial_number);
    CueInterval_fast = nan(1,trial_number);
    Choices_fast = nan(1,trial_number);
    Outcome_fast = zeros(1,trial_number);
    CueInterval_slow = nan(1,trial_number);
    Choices_slow = nan(1,trial_number);
    Outcome_slow = zeros(1,trial_number);
    
    for trial_id = 1:trial_number
        
        params0 = params{sessionID, pseduo_id(trial_id)};
        
        f_tick = params0(1);
        FR_baseline = params0(2);
        A_cue = params0(3);
        FR_action_peak = params0(4);
        lambda_action = params0(5);
        sigma_noise = params0(6);
        % sigma_noise = params0(6)*0.2;
        T_threshold = params0(7);
        
        interval = randsample(CueInterval_type, 1);
        NeuronID(trial_id) = pseduo_id(trial_id);
        
        [FR_total, choice, outcome] = simulate_single_trial(time, interval, f_tick, A_cue, FR_action_peak, lambda_action, sigma_noise, FR_baseline, T_threshold);
        CueInterval(trial_id) = interval;
        Choices(trial_id) = choice + 1;
        Outcome(trial_id) = outcome;
        PSTH(trial_id,:) = FR_total;
        
        [FR_total, choice, outcome] = simulate_single_trial(time, interval, f_tick*scale_factor1, A_cue*scale_factor1, FR_action_peak, lambda_action, sigma_noise, FR_baseline, T_threshold);
        CueInterval_fast(trial_id) = interval;
        Choices_fast(trial_id) = choice + 1;
        Outcome_fast(trial_id) = outcome;
        PSTH_fast(trial_id,:) = FR_total;
        
        [FR_total, choice, outcome] = simulate_single_trial(time, interval, f_tick*scale_factor2, A_cue*scale_factor2, FR_action_peak, lambda_action, sigma_noise, FR_baseline, T_threshold);
        CueInterval_slow(trial_id) = interval;
        Choices_slow(trial_id) = choice + 1;
        Outcome_slow(trial_id) = outcome;
        PSTH_slow(trial_id,:) = FR_total;
        
    end
    
    %% save simulated PSTH and behavioral data
    PSTH_All{sessionID,1} = PSTH;
    PSTH_All{sessionID,2} = CueInterval;
    PSTH_All{sessionID,3} = Choices;
    PSTH_All{sessionID,4} = Outcome;
    PSTH_All{sessionID,5} = NeuronID;
    
    PSTH_All_fast{sessionID,1} = PSTH_fast;
    PSTH_All_fast{sessionID,2} = CueInterval_fast;
    PSTH_All_fast{sessionID,3} = Choices_fast;
    PSTH_All_fast{sessionID,4} = Outcome_fast;
    
    PSTH_All_slow{sessionID,1} = PSTH_slow;
    PSTH_All_slow{sessionID,2} = CueInterval_slow;
    PSTH_All_slow{sessionID,3} = Choices_slow;
    PSTH_All_slow{sessionID,4} = Outcome_slow;
    
end

%%
P_Long_All = [];
PSTH_Correct_mean = [];
PSTH_Error_mean = [];

P_Long_All_fast = [];
PSTH_Correct_mean_fast = [];
PSTH_Error_mean_fast = [];

P_Long_All_slow = [];
PSTH_Correct_mean_slow = [];
PSTH_Error_mean_slow = [];

for sessionID = 1:size(PSTH_All,1)
    %% Normal
    PSTH = PSTH_All{sessionID,1};
    CueInterval = PSTH_All{sessionID,2};
    Choices = PSTH_All{sessionID,3};
    Outcome = PSTH_All{sessionID,4};
    NeuronID = PSTH_All{sessionID,5};

    for ii=1:length(CueInterval_type)
        sub_psth = PSTH(CueInterval==CueInterval_type(ii) & Outcome==1,:);
        y = mean(sub_psth,1,'omitnan');
        
        sub_psth_error = PSTH(CueInterval==CueInterval_type(ii) & Outcome==0,:);
        y_error = mean(sub_psth_error,1,'omitnan');
        
        P_Long_All(sessionID, ii) = sum(CueInterval==CueInterval_type(ii) & Choices==2)/sum(CueInterval==CueInterval_type(ii));
        
        PSTH_Correct_mean{sessionID, ii} = y;
        PSTH_Error_mean{sessionID, ii} = y_error;
    end
    
    %% Fast
    PSTH_fast = PSTH_All_fast{sessionID,1};
    CueInterval_fast = PSTH_All_fast{sessionID,2};
    Choices_fast = PSTH_All_fast{sessionID,3};
    Outcome_fast = PSTH_All_fast{sessionID,4};

    for ii=1:length(CueInterval_type)
        sub_psth = PSTH(CueInterval_fast==CueInterval_type(ii) & Outcome_fast==1,:);
        y = mean(sub_psth,1,'omitnan');
        
        sub_psth_error = PSTH(CueInterval_fast==CueInterval_type(ii) & Outcome_fast==0,:);
        y_error = mean(sub_psth_error,1,'omitnan');
        
        P_Long_All_fast(sessionID, ii) = sum(CueInterval_fast==CueInterval_type(ii) & Choices_fast==2)/sum(CueInterval_fast==CueInterval_type(ii));
        
        PSTH_Correct_mean_fast{sessionID, ii} = y;
        PSTH_Error_mean_fast{sessionID, ii} = y_error;
    end
    
    %% Slow
    PSTH_slow = PSTH_All_slow{sessionID,1};
    CueInterval_slow = PSTH_All_slow{sessionID,2};
    Choices_slow = PSTH_All_slow{sessionID,3};
    Outcome_slow = PSTH_All_slow{sessionID,4};

    for ii=1:length(CueInterval_type)
        sub_psth = PSTH(CueInterval_slow==CueInterval_type(ii) & Outcome_slow==1,:);
        y = mean(sub_psth,1,'omitnan');
        
        sub_psth_error = PSTH(CueInterval_slow==CueInterval_type(ii) & Outcome_slow==0,:);
        y_error = mean(sub_psth_error,1,'omitnan');
        
        P_Long_All_slow(sessionID, ii) = sum(CueInterval_slow==CueInterval_type(ii) & Choices_slow==2)/sum(CueInterval_slow==CueInterval_type(ii));
        
        PSTH_Correct_mean_slow{sessionID, ii} = y;
        PSTH_Error_mean_slow{sessionID, ii} = y_error;
    end
    
end

%% Plotting behavior
colors = {'black','blue','red'};

figure('Position', [200 200 400 350]);
hold on

temp_P = P_Long_All;
y1 = mean(temp_P,1,'omitnan');
y1_sem = std(temp_P,[],1,'omitnan');
[StimRange1, FitCurve1] = fit_4para_logis_fun(CueInterval_type,y1);

h_errorbar = errorbar(CueInterval_type,y1, y1_sem, 'ok', 'MarkerFaceColor', colors{1}, 'MarkerSize', 10, 'Color', colors{1},'CapSize',0, ...
    'LineWidth',2);
plot(StimRange1, FitCurve1, 'Color', colors{1}, 'linewidth', 2);

temp_P = P_Long_All_fast;
y2 = mean(temp_P,1,'omitnan');
y2_sem = std(temp_P,[],1,'omitnan');
[StimRange2, FitCurve2] = fit_4para_logis_fun(CueInterval_type,y2);

h_errorbar = errorbar(CueInterval_type,y2, y2_sem, 'ok', 'MarkerFaceColor', colors{2}, 'MarkerSize', 10, 'Color', colors{2},'CapSize',0, ...
    'LineWidth',2);
plot(StimRange2, FitCurve2, 'Color', colors{2}, 'linewidth', 2);

temp_P = P_Long_All_slow;
y3 = mean(temp_P,1,'omitnan');
y3_sem = std(temp_P,[],1,'omitnan');
[StimRange3, FitCurve3] = fit_4para_logis_fun(CueInterval_type,y3);

h_errorbar = errorbar(CueInterval_type,y3, y3_sem, 'ok', 'MarkerFaceColor', colors{3}, 'MarkerSize', 10, 'Color', colors{3},'CapSize',0, ...
    'LineWidth',2);
plot(StimRange3, FitCurve3, 'Color', colors{3}, 'linewidth', 2);

xline(1.5, 'k--');

xlim([0.5 2.5]);
ylim([0 1]);
yticks([0 0.5 1]);
xlabel('Time interval (s)');
ylabel('Percent (long)');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 18);

print('Simulated_PyschometricCurve_FastSlow','-dpng');

%% Plot individual pyschometric curve
figure('Position', [200 200 400 350]);
hold on

temp_P = P_Long_All;

for ii=1:size(temp_P, 1)
    [StimRange0, FitCurve0, ~, ~] = fit_4para_logis_fun(CueInterval_type,temp_P(ii,:));
    plot(StimRange0, FitCurve0, 'Color', [0.5 0.5 0.5], 'linewidth', 2);
end

y1 = mean(temp_P,1,'omitnan');
y1_sem = std(temp_P,[],1,'omitnan');
[StimRange1, FitCurve1, ~, ~] = fit_4para_logis_fun(CueInterval_type,y1);

plot(CueInterval_type,y1, 'o', 'MarkerFaceColor', 'k', 'MarkerSize', 10, 'Color', 'k');
plot(StimRange1, FitCurve1, 'Color', 'k', 'linewidth', 2);

xline(1.5, 'k--');

xlim([0.5 2.5]);
ylim([0 1]);
yticks([0 0.5 1]);
xlabel('Time interval (s)');
ylabel('Percent (long)');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 18);

print('Simulated_Individual_PyschometricCurve','-dpng');

%% Plot simulated activity
figure('Position', [200,400, 800,350])
hh = [];
for ii=1:length(CueInterval_type)
    sub_psth = cell2mat(PSTH_Correct_mean(:,ii));
    y = mean(sub_psth,1,'omitnan');
    y_sem = std(sub_psth, [], 1,'omitnan')./sqrt(size(sub_psth,1));
    
    sub_psth_error = cell2mat(PSTH_Error_mean(:,ii));
    y_error = mean(sub_psth_error,1,'omitnan');
    y_sem_error = std(sub_psth_error, [], 1,'omitnan')./sqrt(size(sub_psth_error,1));
    
    hh(ii) = subplot(2,4,ii);
    hold on
    AreaPlot(time,y,y_sem,pl_color(1,:));
    AreaPlot(time,y_error,y_sem_error,pl_color(8,:));
    
    xline([0,CueInterval_type(ii)], 'k--', 'LineWidth',1);
    xlim([-1,4]);
    % xline(1.5, 'g--', 'LineWidth',1);
    xlabel(['Time (s)'],'FontSize',12);
    ylabel('Activity','FontSize',12);
    set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
    
end

linkaxes(hh,'xy');

print('Simulated_Activity','-dpng');

%% Correlation between interval-offset activity and interval duration
peak_before_2ndCue = [];
for ii=1:length(CueInterval_type)  
    
    sub_psth = cell2mat(PSTH_Correct_mean(:,ii));
    sub_psth = mean(sub_psth, 1, 'omitnan');
    psth_temp = sub_psth(1,time<=CueInterval_type(ii));
    peak_before_2ndCue(1, ii) = psth_temp(end);
    
    sub_psth = cell2mat(PSTH_Error_mean(:,ii));
    sub_psth = mean(sub_psth, 1, 'omitnan');
    psth_temp = sub_psth(1,time<=CueInterval_type(ii));
    peak_before_2ndCue(2, ii) = psth_temp(end);
end

x = CueInterval_type;
y1 = peak_before_2ndCue(1,:);
y2 = peak_before_2ndCue(2,:);

figure('Position', [200,400, 500,250]);

subplot(1,2,1)
hold on;
scatter(x, y1, 'b', 'filled'); % Scatter plot with black dots
[p,S] = polyfit(x, y1, 1); % Linear fit
y_fit = polyval(p, x); % Fit and plot regression line
plot(x, y_fit, 'b', 'LineWidth', 1.5); % Plot regression line
[r, pval] = corr(x', y1'); % Compute correlation

% Add shaded confidence interval
X_fit = linspace(min(x), max(x), 100);
[Y_fit, delta] = polyconf(p, X_fit,S, 'Alpha', 0.05, 'predopt', 'curve');
% Plot shaded confidence interval
fill([X_fit, fliplr(X_fit)], [Y_fit + delta, fliplr(Y_fit - delta)], [0.5 0.5 0.5], 'FaceAlpha', 0.3, 'EdgeColor', 'none');

xlim([0.4,2.6]);
% Axis labels and formatting
xlabel('Time interval (s)');
ylabel('Activity peak', 'FontSize', 12);
title(['r = ',num2str(r),'; p = ',num2str(pval)],'FontSize', 10)
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');

subplot(1,2,2)
hold on;
scatter(x, y2, 'r', 'filled'); % Scatter plot with black dots
[p,S] = polyfit(x, y2, 1); % Linear fit
y_fit = polyval(p, x); % Fit and plot regression line
plot(x, y_fit, 'r', 'LineWidth', 1.5); % Plot regression line
[r, pval] = corr(x', y2'); % Compute correlation

% Add shaded confidence interval
X_fit = linspace(min(x), max(x), 100);
[Y_fit, delta] = polyconf(p, X_fit,S, 'Alpha', 0.05, 'predopt', 'curve');
% Plot shaded confidence interval
fill([X_fit, fliplr(X_fit)], [Y_fit + delta, fliplr(Y_fit - delta)], [0.5 0.5 0.5], 'FaceAlpha', 0.3, 'EdgeColor', 'none');

xlim([0.4,2.6]);
% Axis labels and formatting
xlabel('Time interval (s)');
ylabel('Activity peak', 'FontSize', 12);
title(['r = ',num2str(r),'; p = ',num2str(pval)],'FontSize', 10)
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');

print('Simulated_ActivityIntervalCorrelation','-dpng');
