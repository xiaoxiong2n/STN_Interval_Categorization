%% Summary of behavioral data during the auditory frequency categorization task
%%
CueFreq_type = [3.0000    3.7750    4.7510    5.9800    7.5250    9.4710   11.9190   15.2500];
f_oct = log2(CueFreq_type);
f_change = [-1.17, -0.83, -0.5, -0.165, 0.165, 0.5, 0.83, 1.17];

colors = {'black', 'blue'};
labels = {'Control', 'Laser'};

%%
tem = dir('*TwoAFC_MultiSound*.mat');

CorrectRate_All = [];
P_ChoseHigh_All = [];
Performance_All = [];

for session_id = 1:numel(tem)
    %% Load the data
    load(tem(session_id).name);
    disp(tem(session_id).name)

    TrialTypes = SessionData.TrialTypes;
    Outcomes = SessionData.Outcomes;
    TrialFreq = SessionData.TrialFreq/1000;
    LaserTrial = SessionData.LaserTrial;

    Choices = nan(1,length(TrialTypes)); % 1, low; 2, high
    Choices(TrialTypes==1 & Outcomes==1) = 1;
    Choices(TrialTypes==1 & Outcomes==0) = 2;
    Choices(TrialTypes==2 & Outcomes==0) = 1;
    Choices(TrialTypes==2 & Outcomes==1) = 2;
    
    CorrectRate_All(session_id,1) = sum(Outcomes==1 & LaserTrial==0)/sum(Outcomes<2 & LaserTrial==0); % laser off
    CorrectRate_All(session_id,2) = sum(Outcomes==1 & LaserTrial==1)/sum(Outcomes<2 & LaserTrial==1); % laser on

    P_ChoseHigh_LaserOFF = calculateP_ChoseHigh(CueFreq_type, TrialFreq(LaserTrial==0), Choices(LaserTrial==0)); % laser off
    [StimRange1, FitCurve1, ~, ~, fitted_parms1] = fit_4para_logis_fun(f_change(~isnan(P_ChoseHigh_LaserOFF)),P_ChoseHigh_LaserOFF(~isnan(P_ChoseHigh_LaserOFF)));
    P_ChoseHigh_All{session_id,1} = P_ChoseHigh_LaserOFF;
    P_ChoseHigh_All{session_id,2} = StimRange1;
    P_ChoseHigh_All{session_id,3} = FitCurve1;
    P_ChoseHigh_All{session_id,4} = fitted_parms1;
    P_ChoseHigh_All{session_id,5} = [TrialFreq(LaserTrial==0)', Choices(LaserTrial==0)', Outcomes(LaserTrial==0)'];
    
    P_ChoseHigh_LaserON = calculateP_ChoseHigh(CueFreq_type, TrialFreq(LaserTrial==1), Choices(LaserTrial==1)); % laser on
    [StimRange2, FitCurve2, ~, ~, fitted_parms2] = fit_4para_logis_fun(f_change(~isnan(P_ChoseHigh_LaserON)),P_ChoseHigh_LaserON(~isnan(P_ChoseHigh_LaserON)));
    P_ChoseHigh_All{session_id,6} = P_ChoseHigh_LaserON;
    P_ChoseHigh_All{session_id,7} = StimRange2;
    P_ChoseHigh_All{session_id,8} = FitCurve2;
    P_ChoseHigh_All{session_id,9} = fitted_parms2;
    P_ChoseHigh_All{session_id,10} = [TrialFreq(LaserTrial==1)', Choices(LaserTrial==1)', Outcomes(LaserTrial==1)'];
    
    %%
    Performance_All{session_id,1} = [1-P_ChoseHigh_LaserOFF(1:4),P_ChoseHigh_LaserOFF(5:8)];
    Performance_All{session_id,2} = [1-P_ChoseHigh_LaserON(1:4),P_ChoseHigh_LaserON(5:8)];
    %%
    figure('Position', [200 200 400 350]);
    hold on
    
    plot(f_change, P_ChoseHigh_LaserOFF,  'ok', 'MarkerFaceColor', colors{1}, 'MarkerSize', 10, 'Color', colors{1})
    plot(StimRange1, FitCurve1, 'Color', colors{1}, 'linewidth', 2, 'DisplayName', labels{1});
    
    plot(f_change, P_ChoseHigh_LaserON,  'ok', 'MarkerFaceColor', colors{2}, 'MarkerSize', 10, 'Color', colors{2})
    plot(StimRange2, FitCurve2, 'Color', colors{2}, 'linewidth', 2, 'DisplayName', labels{2});
    
    ylim([0 1]);
    yticks([0 0.5 1]);
    xlabel('Freq change');
    ylabel('Percent (high)');
    set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 18);

end

%%
P_ChoseHigh1 = cell2mat(P_ChoseHigh_All(:,1));
P_ChoseHigh2 = cell2mat(P_ChoseHigh_All(:,6));

P_ChoseHigh1_mean = mean(P_ChoseHigh1,1,'omitnan');
P_ChoseHigh1_sem = std(P_ChoseHigh1,[],1,'omitnan')./sqrt(sum(~isnan(P_ChoseHigh1)));
P_ChoseHigh2_mean = mean(P_ChoseHigh2,1,'omitnan');
P_ChoseHigh2_sem = std(P_ChoseHigh2,[],1,'omitnan')./sqrt(sum(~isnan(P_ChoseHigh2)));

[StimRange1, FitCurve1, ~, ~, ~] = fit_4para_logis_fun(f_change(~isnan(P_ChoseHigh1_mean)),P_ChoseHigh1_mean(~isnan(P_ChoseHigh1_mean)));
[StimRange2, FitCurve2, ~, ~, ~] = fit_4para_logis_fun(f_change(~isnan(P_ChoseHigh2_mean)),P_ChoseHigh2_mean(~isnan(P_ChoseHigh2_mean)));

%% Plotting
figure('Position', [200 200 800 350]);

subplot(1,2,1)
hold on
h_errorbar = errorbar(f_change, P_ChoseHigh1_mean, P_ChoseHigh1_sem, 'ok', 'MarkerFaceColor', colors{1}, 'MarkerSize', 10, 'Color', colors{1},'CapSize',0, ...
    'LineWidth',2);
h_errorbar.Annotation.LegendInformation.IconDisplayStyle = 'off';
plot(StimRange1, FitCurve1, 'Color', colors{1}, 'linewidth', 2, 'DisplayName', labels{1});

h_errorbar = errorbar(f_change, P_ChoseHigh2_mean, P_ChoseHigh2_sem, 'ok', 'MarkerFaceColor', colors{2}, 'MarkerSize', 10, 'Color', colors{2},'CapSize',0, ...
    'LineWidth',2);
h_errorbar.Annotation.LegendInformation.IconDisplayStyle = 'off';
plot(StimRange2, FitCurve2, 'Color', colors{2}, 'linewidth', 2, 'DisplayName', labels{2});

xlim([-1.4,1.4]);
ylim([0 1]);
yticks([0 0.5 1]);
xlabel('Freq change');
ylabel('Percent (long)');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 18);
% legend('Location','southeast');

subplot(1,4,3)
hold on

mean_values = mean(CorrectRate_All, 1);
bar_handle1 = bar(1,mean_values(1), 'LineWidth', 1.5);
bar_handle1.FaceColor = [0.2 0.6 0.8];
bar_handle2 = bar(2,mean_values(2), 'LineWidth', 1.5);
bar_handle2.FaceColor = [0.8 0.4 0.1];

x_pos = [ones(size(CorrectRate_All,1),1), 2*ones(size(CorrectRate_All,1),1)]; 
scatter(x_pos(:,1), CorrectRate_All(:,1), 60, 'filled', ...
    'MarkerFaceColor', [0.1 0.3 0.5], 'MarkerEdgeColor', 'k', ...
    'MarkerFaceAlpha', 0.7, 'jitter', 'on', 'jitterAmount', 0.05);

scatter(x_pos(:,2), CorrectRate_All(:,2), 60, 'filled', ...
    'MarkerFaceColor', [0.7 0.2 0.1], 'MarkerEdgeColor', 'k', ...
    'MarkerFaceAlpha', 0.7, 'jitter', 'on', 'jitterAmount', 0.05);

errorbar(1:2, mean_values, std(CorrectRate_All), 'k.', 'LineWidth', 1.5, 'CapSize', 15)

set(gca, 'XTick', 1:2, 'XTickLabel', {'Control', 'Laser'}, ...
    'FontSize', 12, 'LineWidth', 1.2)
ylabel('Correct Rate (%)', 'FontSize', 12)
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');

% Plot performance curve
subplot('Position', [0.75, 0.3, 0.21, 0.42])
hold on

Performance_All_OFF = cell2mat(Performance_All(:,1));
Performance_All_ON = cell2mat(Performance_All(:,2));
y1_mean = mean(Performance_All_OFF,1,'omitnan');
y1_sem = std(Performance_All_OFF,[],1,'omitnan')./sqrt(sum(~isnan(Performance_All_OFF)));
y2_mean = mean(Performance_All_ON,1,'omitnan');
y2_sem = std(Performance_All_ON,[],1,'omitnan')./sqrt(sum(~isnan(Performance_All_ON)));

h_errorbar = errorbar(f_change, y1_mean, y1_sem, 'ok', 'MarkerFaceColor', colors{1}, 'MarkerSize', 8, 'Color', colors{1},'CapSize',0, ...
    'LineWidth',2);
plot(f_change, y1_mean, 'Color', colors{1}, 'linewidth', 2, 'DisplayName', labels{1});

h_errorbar = errorbar(f_change, y2_mean, y2_sem, 'ok', 'MarkerFaceColor', colors{2}, 'MarkerSize', 8, 'Color', colors{2},'CapSize',0, ...
    'LineWidth',2);
plot(f_change, y2_mean, 'Color', colors{2}, 'linewidth', 2, 'DisplayName', labels{2});

yline(0.5,'k--','LineWidth',2);
xlim([-1.4 1.4]);
ylim([0.4 1]);
yticks([0.4:0.2:1]);
xlabel('Freq change');
ylabel('Correct');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 12);

%% Function to calculate P_ChoseLong
function P_ChoseHigh = calculateP_ChoseHigh(cue_type, CueInterval, Choices)
    P_ChoseHigh = nan(1,length(cue_type));
    
    for k = 1:length(cue_type)
        cue_temp = Choices(CueInterval==cue_type(k));
        if ~isempty(cue_temp) && ~all(isnan(cue_temp))
            P_ChoseHigh(k) = mean(cue_temp(~isnan(cue_temp)) == 2,'omitnan');
        end
    end
end
