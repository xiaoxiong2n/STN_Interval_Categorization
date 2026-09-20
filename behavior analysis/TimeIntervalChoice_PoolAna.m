%% Time interval data analysis
%% Pool the data from different mice
fig_name = 'ST';
tem = dir([fig_name,'*_TimeIntervalChoice*.mat']);

CueIntervalSum = [];
ChoicesSum = [];
LaserTrialSum = [];
P_ChoseLong_SessionSum = [];

cue_type = [0.6  1.05  1.26  1.38  1.62  1.74  1.95  2.4];

for session_id = 1:numel(tem)
    %% load the data
    load(tem(session_id).name);
    disp(tem(session_id).name)
    
    %%
    TrialTypes = SessionData.TrialTypes;
    Outcomes = SessionData.Outcomes;
    LaserTrial = SessionData.LaserTrial;
    
    CorrectRate = sum(Outcomes==1)/length(Outcomes);
    OmissionRate = sum(Outcomes==3)/length(Outcomes);
    
    CueLight_Intensity = SessionData.CueLight_Intensity;
    CueInterval = SessionData.CueInterval;
    
    cue_type = unique(CueInterval);

    Choices = nan(1,length(TrialTypes));% 1, left; 2, right
    for k = 1:length(TrialTypes)
        if TrialTypes(k)==1 && Outcomes(k)==1
            Choices(k) = 1;
        elseif TrialTypes(k)==1 && Outcomes(k)==0
            Choices(k) = 2;
        elseif TrialTypes(k)==2 && Outcomes(k)==0
            Choices(k) = 1;
        elseif TrialTypes(k)==2 && Outcomes(k)==1
            Choices(k) = 2;
        end
    end
    
    CueIntervalSum = [CueIntervalSum, CueInterval];
    ChoicesSum = [ChoicesSum, Choices];
    LaserTrialSum = [LaserTrialSum, LaserTrial];
 %% Calculate the choice percentage of each session
    P_ChoseLong_temp = nan(1, length(cue_type));
    for k = 1:length(cue_type)
        cue_temp = Choices(CueInterval == cue_type(k) & LaserTrial == 1);
        if ~isempty(cue_temp) && ~all(isnan(cue_temp))
            P_ChoseLong_temp(k) = nanmean(cue_temp == 2);
        end
    end
    P_ChoseLong_SessionSum_ON(session_id, :) = P_ChoseLong_temp;
    
    P_ChoseLong_temp = nan(1, length(cue_type));
    for k = 1:length(cue_type)
        cue_temp = Choices(CueInterval == cue_type(k) & LaserTrial == 0);
        if ~isempty(cue_temp) && ~all(isnan(cue_temp))
            P_ChoseLong_temp(k) = nanmean(cue_temp == 2);
        end
    end
    P_ChoseLong_SessionSum_OFF(session_id, :) = P_ChoseLong_temp;
end

%% Calculate the choice percentage
% cue_type = unique(CueIntervalSum);
P_ChoseLong_LaserON = nan(1,length(cue_type));
P_ChoseLong_LaserOFF = nan(1,length(cue_type));
for k = 1:length(cue_type)
    cue_temp = ChoicesSum(CueIntervalSum==cue_type(k) & LaserTrialSum==1);
    if ~isempty(cue_temp) && ~all(isnan(cue_temp))
        P_ChoseLong_LaserON(k) = mean(cue_temp(~isnan(cue_temp)) == 2,'omitnan');
    end
    
    cue_temp = ChoicesSum(CueIntervalSum==cue_type(k) & LaserTrialSum==0);
    if ~isempty(cue_temp) && ~all(isnan(cue_temp))
        P_ChoseLong_LaserOFF(k) = mean(cue_temp(~isnan(cue_temp)) == 2,'omitnan');
    end
end

%% Fit the pyschometric curve
TimeInterval = cue_type(~isnan(P_ChoseLong_LaserOFF))';
Performance_Long = P_ChoseLong_LaserOFF(~isnan(P_ChoseLong_LaserOFF))';
[StimRange, FitCurve, ~, ~] = fit_4para_logis_fun(TimeInterval,Performance_Long);

TimeInterval2 = cue_type(~isnan(P_ChoseLong_LaserON))';
Performance_Long2 = P_ChoseLong_LaserON(~isnan(P_ChoseLong_LaserON))';
[StimRange2, FitCurve2, ~, ~] = fit_4para_logis_fun(TimeInterval2,Performance_Long2);

% Plot the pyschometric curve
figure('Position', [200 200 600 500]);
hold on

% Calculate standard error
error_ON = std(P_ChoseLong_SessionSum_ON, 'omitnan') / sqrt(size(P_ChoseLong_SessionSum_ON, 1));
error_OFF = std(P_ChoseLong_SessionSum_OFF, 'omitnan') / sqrt(size(P_ChoseLong_SessionSum_OFF, 1));

% Plot data points and curves for Laser ON
% h1_data = plot(TimeInterval, Performance_Long, 'ok', 'MarkerSize', 8, 'MarkerFaceColor', 'blue');
h1_fit = plot(StimRange, FitCurve, 'k', 'linewidth', 2.5);

% Plot data points and curves for Laser OFF
% h2_data = plot(TimeInterval, Performance_Long2, 'ob', 'MarkerSize', 8, 'MarkerFaceColor', 'black');
h2_fit = plot(StimRange, FitCurve2, 'b', 'linewidth', 2.5);

% Plot vertical dashed line at x = 1.5
plot([1.5 1.5], [0, 1], 'k--');

% Set axis limits and labels
set(gca, 'xlim', [0.5 2.5], 'ylim', [0 1], 'ytick', [0 0.5 1]);
xlabel('Time interval (s)');
ylabel('Percent (long)');

% Customize axes
set(gca, 'TickDir', 'Out', 'box', 'off', 'FontSize', 16);

% Add legend for Fit curves only
legend([h1_fit, h2_fit], 'Fit (Laser ON)', 'Fit (Laser OFF)', 'Location', 'SouthEast');

errorbar(TimeInterval, P_ChoseLong_LaserON, error_ON, 'o', 'MarkerFaceColor', [0.1 0.5 1], 'MarkerSize', 10, 'Color', [0.1 0.5 1], 'CapSize',0, ...
    'LineWidth',2);

% Add error bars for Laser OFF
errorbar(TimeInterval, P_ChoseLong_LaserOFF, error_OFF, 'o', 'MarkerFaceColor', [0.5 0.5 0.5], 'MarkerSize', 10, 'Color', [0.5 0.5 0.5], 'CapSize',0, ...
    'LineWidth',2);
