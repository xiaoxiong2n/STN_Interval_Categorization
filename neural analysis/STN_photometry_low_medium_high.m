%% Divided trials into low, medium, and high terciles
%% load data
load('STN_Photometry_PSTH_Sum_All.mat')
cc = colorGradient([0.3804    0.6392    0.8627],[0.0549    0.1216   1],8); % gradient color
pl_color = [0.8 0.2 0
    0.5 0.5 0.5
    0 0.2 0.8];

%% plot photometry
psth0 = nan(size(PSTH_Sum_All,1), length(CueInterval_type), 3, length(time));
P_ChoseLong = nan(size(PSTH_Sum_All,1), length(CueInterval_type), 3);

for k=1:size(PSTH_Sum_All,1)
    
    CueInterval = PSTH_Sum_All{k, 5};
    Outcomes = PSTH_Sum_All{k, 6};
    Choices = PSTH_Sum_All{k, 7};
    
    psth_1stCue = PSTH_Sum_All{k, 1};
    psth_2ndCue = PSTH_Sum_All{k, 8};
    psth_action = PSTH_Sum_All{k, 9};
    
    ActivityInterval = [];
    % average activity during interval
    for m = 1:length(CueInterval)
        ActivityInterval(m,1) = mean(psth_1stCue(m, time>0 & time<=CueInterval(m)),'omitnan');
    end
    
    sel = [];
    for ii=1:length(CueInterval_type)
        temp = ActivityInterval(CueInterval==CueInterval_type(ii));        
        terciles = quantile(temp, [1/3, 2/3]);
        
        sel_low = (CueInterval'==CueInterval_type(ii) & ActivityInterval<=terciles(1));
        sel_medium = (CueInterval'==CueInterval_type(ii) & ActivityInterval>terciles(1) & ActivityInterval<=terciles(2));
        sel_high = (CueInterval'==CueInterval_type(ii) & ActivityInterval>terciles(2));
        sel{ii,1} = sel_low;  sel{ii,2} = sel_medium;  sel{ii,3} = sel_high;  
        
        psth0(k,ii,1,:) = mean(psth_1stCue(sel_low,:),1);
        psth0(k,ii,2,:) = mean(psth_1stCue(sel_medium,:),1);
        psth0(k,ii,3,:) = mean(psth_1stCue(sel_high,:),1);
        
        P_ChoseLong(k,ii,1) = sum(sel_low & Choices'==2)/sum(sel_low);
        P_ChoseLong(k,ii,2) = sum(sel_medium & Choices'==2)/sum(sel_low);
        P_ChoseLong(k,ii,3) = sum(sel_high & Choices'==2)/sum(sel_low);
    end
    
end

psth_low = squeeze(psth0(:,:,1,:));
psth_medium = squeeze(psth0(:,:,2,:));
psth_high = squeeze(psth0(:,:,3,:));

figure('Position', [200,400, 800,350])
hh = [];
for ii=1:length(CueInterval_type)
    sub_psth = squeeze(psth_low(:,ii,:));
    y1 = mean(sub_psth,1,'omitnan');
    y1_sem = std(sub_psth, [], 1,'omitnan')./sqrt(size(sub_psth,1));
    
    sub_psth = squeeze(psth_medium(:,ii,:));
    y2 = mean(sub_psth,1,'omitnan');
    y2_sem = std(sub_psth, [], 1,'omitnan')./sqrt(size(sub_psth,1));
    
    sub_psth = squeeze(psth_high(:,ii,:));
    y3 = mean(sub_psth,1,'omitnan');
    y3_sem = std(sub_psth, [], 1,'omitnan')./sqrt(size(sub_psth,1));
    
    time_interest = time(time>=0 & time<=CueInterval_type(ii));
    y1_interest = y1(time>=0 & time<=CueInterval_type(ii));
    y3_interest = y3(time>=0 & time<=CueInterval_type(ii));
    area_between_curves = zeros(1,length(time_interest));
    for jj=2:length(time_interest)
        area_between_curves(jj) = trapz(time_interest(1:jj), y3_interest(1:jj)-y1_interest(1:jj));
    end
 
    hh(ii) = subplot(2,4,ii);
    hold on
    AreaPlot(time,y1,y1_sem,pl_color(1,:));
    AreaPlot(time,y2,y2_sem,pl_color(2,:));
    AreaPlot(time,y3,y3_sem,pl_color(3,:));
    
    plot(time_interest, area_between_curves, 'k', 'LineWidth', 1.5)
    
    xline([0,1.5], 'k--', 'LineWidth',1);
    xlim([-1,4]);
    xline(CueInterval_type(ii), 'g--', 'LineWidth',1);
    xlabel(['Time (s)'],'FontSize',12);
    ylabel('dF (zscore)','FontSize',12);
    set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
    
end
linkaxes(hh,'xy');

%% plot psychometric curve
P_ChoseLong_mean = squeeze(mean(P_ChoseLong,1,'omitnan')); % Calculate the choice percentage
P_ChoseLong_sem = squeeze(std(P_ChoseLong,[],1,'omitnan'))./sqrt(size(P_ChoseLong,1));

Performance_Long1 = P_ChoseLong_mean(:,1)';
Performance_Long2 = P_ChoseLong_mean(:,2)';
Performance_Long3 = P_ChoseLong_mean(:,3)';
performance_sem1 = P_ChoseLong_sem(:,1)';
performance_sem2 = P_ChoseLong_sem(:,2)';
performance_sem3 = P_ChoseLong_sem(:,3)';

% Fit the pyschometric curve
TimeInterval = CueInterval_type;
[StimRange1, FitCurve1, ~, ~,fitted_parms1] = fit_4para_logis_fun(TimeInterval,Performance_Long1);
[StimRange2, FitCurve2, ~, ~,fitted_parms2] = fit_4para_logis_fun(TimeInterval,Performance_Long2);
[StimRange3, FitCurve3, ~, ~,fitted_parms3] = fit_4para_logis_fun(TimeInterval,Performance_Long3);

figure('Position', [300 300 400 350]);
hold on
plot(TimeInterval, Performance_Long1, 'ok', 'MarkerSize', 8, 'MarkerFaceColor', pl_color(1,:));
errorbar(TimeInterval, Performance_Long1, performance_sem1, 'o', 'MarkerFaceColor', [0.1 0.5 1], 'MarkerSize', 10, 'Color', pl_color(1,:), 'CapSize',0, ...
    'LineWidth',2);
plot(StimRange1, FitCurve1, 'color', pl_color(1,:), 'linewidth', 2.5);

plot(TimeInterval, Performance_Long2, 'ok', 'MarkerSize', 8, 'MarkerFaceColor', pl_color(2,:));
errorbar(TimeInterval, Performance_Long2, performance_sem2, 'o', 'MarkerFaceColor', [0.1 0.5 1], 'MarkerSize', 10, 'Color', pl_color(2,:), 'CapSize',0, ...
    'LineWidth',2);
plot(StimRange2, FitCurve2, 'color', pl_color(2,:), 'linewidth', 2.5);

plot(TimeInterval, Performance_Long3, 'ok', 'MarkerSize', 8, 'MarkerFaceColor', pl_color(3,:));
errorbar(TimeInterval, Performance_Long3, performance_sem3, 'o', 'MarkerFaceColor', [0.1 0.5 1], 'MarkerSize', 10, 'Color', pl_color(3,:), 'CapSize',0, ...
    'LineWidth',2);
plot(StimRange3, FitCurve3, 'color', pl_color(3,:), 'linewidth', 2.5);

xline([1.5], 'k--');

set(gca, 'xlim', [0.5 2.5], 'ylim', [0 1], 'ytick', [0 0.5 1]);
xlabel('Time interval (s)');
ylabel('Percent (long)');
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 16, 'box','off');
