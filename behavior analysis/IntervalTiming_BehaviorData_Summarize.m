%% Summary of behavioral data during the interval-timing task
%%
CueInterval_type = [0.6  1.05  1.26  1.38  1.62  1.74  1.95  2.4];

colors = {'black', 'blue'};
labels = {'Control', 'Laser'};

%% behavior data
tem = dir('*_TimeInterval*.mat');

CorrectRate_All = [];
P_ChoseLong_All = [];
Performance_All = [];

for session_id = 1:numel(tem)
    %% Load the data
    load(tem(session_id).name);
    disp(tem(session_id).name)

    TrialTypes = SessionData.TrialTypes;
    Outcomes = SessionData.Outcomes;
    CueInterval = SessionData.CueInterval;
    LaserTrial = SessionData.LaserTrial;
    LaserTrial2 = [0, LaserTrial(1:end-1)];
    LaserTrial3 = (LaserTrial==0 & LaserTrial2==1);

    Choices = nan(1,length(TrialTypes)); % 1, left; 2, right
    Choices(TrialTypes==1 & Outcomes==1) = 1;
    Choices(TrialTypes==1 & Outcomes==0) = 2;
    Choices(TrialTypes==2 & Outcomes==0) = 1;
    Choices(TrialTypes==2 & Outcomes==1) = 2;
    
    CorrectRate_All(session_id,1) = sum(Outcomes==1 & LaserTrial==0)/sum(Outcomes<2 & LaserTrial==0); % laser off
    CorrectRate_All(session_id,2) = sum(Outcomes==1 & LaserTrial3==1)/sum(Outcomes<2 & LaserTrial3==1); % laser on

    P_ChoseLong_LaserOFF = calculateP_ChoseLong(CueInterval_type, CueInterval(LaserTrial==0), Choices(LaserTrial==0)); % laser off
    [StimRange1, FitCurve1, ~, ~, fitted_parms1] = fit_4para_logis_fun(CueInterval_type(~isnan(P_ChoseLong_LaserOFF)),P_ChoseLong_LaserOFF(~isnan(P_ChoseLong_LaserOFF)));
    P_ChoseLong_All{session_id,1} = P_ChoseLong_LaserOFF;
    P_ChoseLong_All{session_id,2} = StimRange1;
    P_ChoseLong_All{session_id,3} = FitCurve1;
    P_ChoseLong_All{session_id,4} = fitted_parms1;
    P_ChoseLong_All{session_id,5} = [CueInterval(LaserTrial==0)', Choices(LaserTrial==0)', Outcomes(LaserTrial==0)'];
    
    P_ChoseLong_LaserON = calculateP_ChoseLong(CueInterval_type, CueInterval(LaserTrial3==1), Choices(LaserTrial3==1)); % laser on
    [StimRange2, FitCurve2, ~, ~, fitted_parms2] = fit_4para_logis_fun(CueInterval_type(~isnan(P_ChoseLong_LaserON)),P_ChoseLong_LaserON(~isnan(P_ChoseLong_LaserON)));
    P_ChoseLong_All{session_id,6} = P_ChoseLong_LaserON;
    P_ChoseLong_All{session_id,7} = StimRange2;
    P_ChoseLong_All{session_id,8} = FitCurve2;
    P_ChoseLong_All{session_id,9} = fitted_parms2;
    P_ChoseLong_All{session_id,10} = [CueInterval(LaserTrial==1)', Choices(LaserTrial==1)', Outcomes(LaserTrial==1)'];
    
    %%
    Performance_All{session_id,1} = [1-P_ChoseLong_LaserOFF(1:4),P_ChoseLong_LaserOFF(5:8)];
    Performance_All{session_id,2} = [1-P_ChoseLong_LaserON(1:4),P_ChoseLong_LaserON(5:8)];
    %%
    figure('Position', [200 200 400 350]);
    hold on
    
    plot(CueInterval_type, P_ChoseLong_LaserOFF,  'ok', 'MarkerFaceColor', colors{1}, 'MarkerSize', 10, 'Color', colors{1})
    plot(StimRange1, FitCurve1, 'Color', colors{1}, 'linewidth', 2, 'DisplayName', labels{1});
    
    plot(CueInterval_type, P_ChoseLong_LaserON,  'ok', 'MarkerFaceColor', colors{2}, 'MarkerSize', 10, 'Color', colors{2})
    plot(StimRange2, FitCurve2, 'Color', colors{2}, 'linewidth', 2, 'DisplayName', labels{2});
    
    xlim([0.5 2.5]);
    ylim([0 1]);
    yticks([0 0.5 1]);
    xlabel('Time interval (s)');
    ylabel('Percent (long)');
    set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 18);
    
end

%%
P_ChoseLong1 = cell2mat(P_ChoseLong_All(:,1));
P_ChoseLong2 = cell2mat(P_ChoseLong_All(:,6));

P_ChoseLong1_mean = mean(P_ChoseLong1,1,'omitnan');
P_ChoseLong1_sem = std(P_ChoseLong1,[],1,'omitnan')./sqrt(sum(~isnan(P_ChoseLong1)));
P_ChoseLong2_mean = mean(P_ChoseLong2,1,'omitnan');
P_ChoseLong2_sem = std(P_ChoseLong2,[],1,'omitnan')./sqrt(sum(~isnan(P_ChoseLong2)));

[StimRange1, FitCurve1, ~, ~, ~] = fit_4para_logis_fun(CueInterval_type(~isnan(P_ChoseLong1_mean)),P_ChoseLong1_mean(~isnan(P_ChoseLong1_mean)));
[StimRange2, FitCurve2, ~, ~, ~] = fit_4para_logis_fun(CueInterval_type(~isnan(P_ChoseLong2_mean)),P_ChoseLong2_mean(~isnan(P_ChoseLong2_mean)));

%% Plotting
figure('Position', [200 200 800 350]);

subplot(1,2,1)
hold on
h_errorbar = errorbar(CueInterval_type, P_ChoseLong1_mean, P_ChoseLong1_sem, 'ok', 'MarkerFaceColor', colors{1}, 'MarkerSize', 10, 'Color', colors{1},'CapSize',0, ...
    'LineWidth',2);
h_errorbar.Annotation.LegendInformation.IconDisplayStyle = 'off';
plot(StimRange1, FitCurve1, 'Color', colors{1}, 'linewidth', 2, 'DisplayName', labels{1});

h_errorbar = errorbar(CueInterval_type, P_ChoseLong2_mean, P_ChoseLong2_sem, 'ok', 'MarkerFaceColor', colors{2}, 'MarkerSize', 10, 'Color', colors{2},'CapSize',0, ...
    'LineWidth',2);
h_errorbar.Annotation.LegendInformation.IconDisplayStyle = 'off';
plot(StimRange2, FitCurve2, 'Color', colors{2}, 'linewidth', 2, 'DisplayName', labels{2});

xlim([0.5 2.5]);
ylim([0 1]);
yticks([0 0.5 1]);
xlabel('Time interval (s)');
ylabel('Percent (long)');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 18);
% legend('Location','southeast');

subplot(1,4,3)
hold on

mean_values = mean(CorrectRate_All, 1); % 计算均值
bar_handle1 = bar(1,mean_values(1), 'LineWidth', 1.5);
bar_handle1.FaceColor = [0.2 0.6 0.8]; % 控制组颜色
bar_handle2 = bar(2,mean_values(2), 'LineWidth', 1.5);
bar_handle2.FaceColor = [0.8 0.4 0.1]; % 激光组颜色

% 绘制个体数据点
x_pos = [ones(size(CorrectRate_All,1),1), 2*ones(size(CorrectRate_All,1),1)]; % 水平位置微调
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

h_errorbar = errorbar(CueInterval_type, y1_mean, y1_sem, 'ok', 'MarkerFaceColor', colors{1}, 'MarkerSize', 8, 'Color', colors{1},'CapSize',0, ...
    'LineWidth',2);
plot(CueInterval_type, y1_mean, 'Color', colors{1}, 'linewidth', 2, 'DisplayName', labels{1});

h_errorbar = errorbar(CueInterval_type, y2_mean, y2_sem, 'ok', 'MarkerFaceColor', colors{2}, 'MarkerSize', 8, 'Color', colors{2},'CapSize',0, ...
    'LineWidth',2);
plot(CueInterval_type, y2_mean, 'Color', colors{2}, 'linewidth', 2, 'DisplayName', labels{2});

yline(0.5,'k--','LineWidth',2);
xlim([0.5 2.5]);
ylim([0.4 1]);
yticks([0.4:0.2:1]);
xlabel('Time interval (s)');
ylabel('Correct');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 12);

fitted_parms1 = cell2mat(P_ChoseLong_All(:,4)); 
fitted_parms2 = cell2mat(P_ChoseLong_All(:,9));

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
