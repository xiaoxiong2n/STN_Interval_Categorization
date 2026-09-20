%%
cue_type = [0.6  1.05  1.26  1.38  1.62  1.74  1.95  2.4];

%% pre-lesion
tem = dir('*pre_TwoAFC_TimeInterval*.mat');
P_long_pre = [];
CorrectRate_pre = [];
FittedPars_pre = [];
Fitted_curves_pre = [];

for session_id = 1:numel(tem)
    %% Load the data
    load(tem(session_id).name);
    disp(tem(session_id).name)

    TrialTypes = SessionData.TrialTypes;
    Outcomes = SessionData.Outcomes;
    CueInterval = SessionData.CueInterval;
    cue_type = unique(CueInterval);

    Choices = nan(1,length(TrialTypes)); % 1, left; 2, right
    Choices(TrialTypes==1 & Outcomes==1) = 1;
    Choices(TrialTypes==1 & Outcomes==0) = 2;
    Choices(TrialTypes==2 & Outcomes==0) = 1;
    Choices(TrialTypes==2 & Outcomes==1) = 2;
    
    CorrectRate_pre(session_id) = sum(Outcomes==1)/sum(Outcomes<2);

    P_ChoseLong = calculateP_ChoseLong(cue_type, CueInterval, Choices);
    P_long_pre = [P_long_pre; P_ChoseLong];
    
    %%
    [StimRange, FitCurve, fit_model, ~, fitted_parms] = fit_4para_logis_fun(cue_type,P_ChoseLong);
    FittedPars_pre(session_id,:) = fitted_parms;
    Fitted_curves_pre{session_id,1} = StimRange;
    Fitted_curves_pre{session_id,2} = FitCurve;
    
end

%% post-lesion
tem = dir('*post_TwoAFC_TimeInterval*.mat');
P_long_post = [];
CorrectRate_post = [];
FittedPars_post = [];
Fitted_curves_post = [];

for session_id = 1:numel(tem)
    %% Load the data
    load(tem(session_id).name);
    disp(tem(session_id).name)

    TrialTypes = SessionData.TrialTypes;
    Outcomes = SessionData.Outcomes;
    CueInterval = SessionData.CueInterval;

    Choices = nan(1,length(TrialTypes)); % 1, left; 2, right
    Choices(TrialTypes==1 & Outcomes==1) = 1;
    Choices(TrialTypes==1 & Outcomes==0) = 2;
    Choices(TrialTypes==2 & Outcomes==0) = 1;
    Choices(TrialTypes==2 & Outcomes==1) = 2;
    
    CorrectRate_post(session_id) = sum(Outcomes==1)/sum(Outcomes<2);

    P_ChoseLong = calculateP_ChoseLong(cue_type, CueInterval, Choices);
    P_long_post = [P_long_post; P_ChoseLong];
    
    %%
    [StimRange, FitCurve, fit_model, ~, fitted_parms] = fit_4para_logis_fun(cue_type,P_ChoseLong);
    FittedPars_post(session_id,:) = fitted_parms;
    Fitted_curves_post{session_id,1} = StimRange;
    Fitted_curves_post{session_id,2} = FitCurve;
    
end

%% Plotting
figure('Position', [200 200 400 350]);
hold on

colors = {'black', 'red'};
labels = {'pre', 'post'};
datasets = {P_long_pre, P_long_post};
grouped_fitted_parms = [];

for i = 1:length(datasets)
    P_long = datasets{i};
    P_ChoseLong = mean(P_long,1,'omitnan');
    P_ChoseLong_sem = std(P_long,[],1,'omitnan');

    TimeInterval = cue_type(~isnan(P_ChoseLong));
    Performance_Long = P_ChoseLong(~isnan(P_ChoseLong));   
    
    [StimRange, FitCurve, fit_model, ~, fitted_parms] = fit_4para_logis_fun(TimeInterval,Performance_Long);
    grouped_fitted_parms{i} = fitted_parms; % [u, l, b, s, pse]

    %%
    h_errorbar = errorbar(TimeInterval, Performance_Long, P_ChoseLong_sem, 'ok', 'MarkerFaceColor', colors{i}, 'MarkerSize', 10, 'Color', colors{i},'CapSize',0, ...
    'LineWidth',2);
    h_errorbar.Annotation.LegendInformation.IconDisplayStyle = 'off';
    plot(StimRange, FitCurve, 'Color', colors{i}, 'linewidth', 2, 'DisplayName', labels{i});
end

xlim([0.5 2.5]);
ylim([0 1]);
yticks([0 0.5 1]);
xlabel('Time interval (s)');
ylabel('Percent (long)');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 18);

%% variance
variance_pre = [];
variance_post = [];
varianceWeb_pre = [];
varianceWeb_post = [];
for k=1:length(cue_type)
    variance_pre(k) = std(P_long_pre(:,k),'omitnan');
    varianceWeb_pre(k) = std(P_long_pre(:,k),'omitnan')/cue_type(k);
    variance_post(k) = std(P_long_post(:,k),'omitnan');
    varianceWeb_post(k) = std(P_long_post(:,k),'omitnan')/cue_type(k);
end

%% Plotting Figure
figure('Position', [200 200 800 350]);

subplot(1,2,1)
hold on
for ii = 1:size(Fitted_curves_pre,1)
    StimRange = Fitted_curves_pre{ii,1};
    FitCurve = Fitted_curves_pre{ii,2};
    Alpha = 0.3;
    plot(StimRange, FitCurve, 'Color', [0.5, 0.5, 0.5, Alpha], 'linewidth', 2);
end
P_ChoseLong = nanmean(P_long_pre);
error = nanstd(P_long_pre);
[StimRange, FitCurve, fit_model, ~, fitted_parms] = fit_4para_logis_fun(cue_type,P_ChoseLong);

h_errorbar = errorbar(cue_type, P_ChoseLong, error, 'ok', 'MarkerFaceColor', 'black', 'MarkerSize', 10, 'Color', 'black','CapSize',0, ...
'LineWidth',2);
h_errorbar.Annotation.LegendInformation.IconDisplayStyle = 'off';
plot(StimRange, FitCurve, 'Color', 'black', 'linewidth', 2, 'DisplayName', 'Control');

xlim([0.5 2.5]);
ylim([0 1]);
yticks([0 0.5 1]);
xlabel('Time interval (s)');
ylabel('Percent (long)');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 18);

subplot(1,2,2)
hold on
for ii = 1:size(Fitted_curves_post,1)
    StimRange = Fitted_curves_post{ii,1};
    FitCurve = Fitted_curves_post{ii,2};
    Alpha = 0.3;
    plot(StimRange, FitCurve, 'Color', [1, 0, 0, Alpha], 'linewidth', 2);
end
P_ChoseLong = nanmean(P_long_post);
error = nanstd(P_long_post);
[StimRange, FitCurve, fit_model, ~, fitted_parms] = fit_4para_logis_fun(cue_type,P_ChoseLong);

h_errorbar = errorbar(cue_type, P_ChoseLong, error, 'ok', 'MarkerFaceColor', 'red', 'MarkerSize', 10, 'Color', 'red','CapSize',0, ...
'LineWidth',2);
h_errorbar.Annotation.LegendInformation.IconDisplayStyle = 'off';
plot(StimRange, FitCurve, 'Color', 'red', 'linewidth', 2, 'DisplayName', 'Lesion');

xlim([0.5 2.5]);
ylim([0 1]);
yticks([0 0.5 1]);
xlabel('Time interval (s)');
ylabel('Percent (long)');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 18);
% legend('Location','southeast');

%%
CR1 = P_long_pre; CR1(:,1:4) = 1-CR1(:,1:4);
CR2 = P_long_post; CR2(:,1:4) = 1-CR2(:,1:4);

figure('Position', [200, 200, 300, 250])
hold on

y1_mean = mean(CR1,1,'omitnan');
y1_sem = std(CR1,[],1,'omitnan')./sqrt(sum(~isnan(CR1)));
y2_mean = mean(CR2,1,'omitnan');
y2_sem = std(CR2,[],1,'omitnan')./sqrt(sum(~isnan(CR2)));

errorbar(cue_type, y1_mean, y1_sem, 'ok', 'MarkerFaceColor', colors{1}, 'MarkerSize', 8, 'Color', colors{1},'CapSize',0, ...
    'LineWidth',2);
plot(cue_type, y1_mean, 'Color', colors{1}, 'linewidth', 2, 'DisplayName', labels{1});

errorbar(cue_type, y2_mean, y2_sem, 'ok', 'MarkerFaceColor', colors{2}, 'MarkerSize', 8, 'Color', colors{2},'CapSize',0, ...
    'LineWidth',2);
plot(cue_type, y2_mean, 'Color', colors{2}, 'linewidth', 2, 'DisplayName', labels{2});

yline(0.5,'k--','LineWidth',2);
xlim([0.5 2.5]);
ylim([0.4 1]);
yticks([0.4:0.2:1]);
xlabel('Time interval (s)');
ylabel('Correct');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 12);

%% Function to calculate P_ChoseLong
function P_ChoseLong = calculateP_ChoseLong(cue_type, CueInterval, Choices)
    P_ChoseLong = nan(1,length(cue_type));
    
    for k = 1:length(cue_type)
        cue_temp = Choices(CueInterval==cue_type(k));
        if ~isempty(cue_temp) && ~all(isnan(cue_temp))
            P_ChoseLong(k) = mean(cue_temp(~isnan(cue_temp)) == 2,'omitnan');
        end
    end
end
