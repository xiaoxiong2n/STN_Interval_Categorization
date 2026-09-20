%% Summarize all STN photometry data
%% plots
psth0 = [];
for k=1:size(PSTH_Sum,1)
    for ii=1:16
        psth0(k,ii,:) = mean(PSTH_Sum{k,ii},1,'omitnan');
    end
end

cc = colorGradient([0.3804    0.6392    0.8627],[0.0549    0.1216   1],8); % gradient color
pl_color = linspecer(8,'sequential');

psth_correct = psth0(:,1:8,:);
psth_error = psth0(:,9:16,:);

figure('Position', [200,400, 800,350])
hh = [];
for ii=1:length(CueInterval_type)
    sub_psth = squeeze(psth_correct(:,ii,:));
    y = mean(sub_psth,1,'omitnan');
    y_sem = std(sub_psth, [], 1,'omitnan')./sqrt(size(sub_psth,1));
    
    sub_psth_error = squeeze(psth_error(:,ii,:));
    y_error = mean(sub_psth_error,1,'omitnan');
    y_sem_error = std(sub_psth_error, [], 1,'omitnan')./sqrt(size(sub_psth_error,1));
    
    hh(ii) = subplot(2,4,ii);
    hold on
    AreaPlot(time,y,y_sem,pl_color(1,:));
    AreaPlot(time,y_error,y_sem_error,pl_color(8,:));
    
    xline([0,1.5], 'k--', 'LineWidth',1);
    xlim([-1,4]);
    xline(CueInterval_type(ii), 'g--', 'LineWidth',1);
    xlabel(['Time (s)'],'FontSize',12);
    ylabel('dF (zscore)','FontSize',12);
    set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
    
end
linkaxes(hh,'xy');

%%
psth_correct_all = squeeze(mean(psth_correct,1,'omitnan'));
psth_error_all = squeeze(mean(psth_error,1,'omitnan'));

peak_before_2ndCue = [];
for ii=1:length(CueInterval_type)  
    psth_temp = psth_correct_all(ii,time<=CueInterval_type(ii));
    peak_before_2ndCue(1, ii) = psth_temp(end);
    
    psth_temp = psth_error_all(ii,time<=CueInterval_type(ii));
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
