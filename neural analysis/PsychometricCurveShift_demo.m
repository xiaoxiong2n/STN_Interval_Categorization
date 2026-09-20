%%
model_fun = @(u,l,b,s,x) ((u-l)*(exp((x-b)./s)./(1+exp((x-b)./s)))+l); % four-parameter logistic function

CueInterval_type = [0, 0.6, 1.05, 1.26, 1.38, 1.62, 1.74, 1.95, 2.4, 3];
CueInterval_used = [0, 0.6, 1.05, 1.26, 1.38, 1.62, 1.74, 1.95, 2.4, 3];
Performance_Long = [0, 0.1, 0.2, 0.34, 0.42, 0.58, 0.66, 0.8, 0.9, 1];

[StimRange, FitCurve, fit_model, fit_gof] = fit_4para_logis_fun(CueInterval_type,Performance_Long);

coeffvalues_all = coeffvalues(fit_model);
u = coeffvalues_all(1);
l = coeffvalues_all(2);
b = coeffvalues_all(3);
s = coeffvalues_all(4);

shift = 0.3; % 0.5

StimRange_extra = linspace(0, 3,100);
FitCurve_extra = model_fun(u,l,b,s,StimRange_extra);
Performance_Long1 = model_fun(u,l,b,s,CueInterval_used);

FitCurve2 = model_fun(u,l,b+shift,s,StimRange);
FitCurve2_extra = model_fun(u,l,b+shift,s,StimRange_extra);
Performance_Long2 = model_fun(u,l,b+shift,s,CueInterval_used);

FitCurve3 = model_fun(u,l,b-shift,s,StimRange);
FitCurve3_extra = model_fun(u,l,b-shift,s,StimRange_extra);
Performance_Long3 = model_fun(u,l,b-shift,s,CueInterval_used);

%% Plot
colors = {'black','blue','red'};

figure('Position', [200 200 800 350]);

subplot(1,2,1)
hold on

plot(CueInterval_used, Performance_Long1, 'o', 'MarkerFaceColor', colors{1},'MarkerEdgeColor', colors{1}, 'MarkerSize', 10);
plot(StimRange, FitCurve, 'Color', colors{1}, 'linewidth', 2);

plot(CueInterval_used, Performance_Long2, 'o', 'MarkerFaceColor', colors{2},'MarkerEdgeColor', colors{2}, 'MarkerSize', 10);
plot(StimRange, FitCurve2, 'Color', colors{2}, 'linewidth', 2);

plot(CueInterval_used, Performance_Long3, 'o', 'MarkerFaceColor', colors{3},'MarkerEdgeColor', colors{3}, 'MarkerSize', 10);
plot(StimRange, FitCurve3, 'Color', colors{3}, 'linewidth', 2);

xline(1.5, 'k--');

xlim([0.5 2.5]);
ylim([0 1]);
yticks([0 0.5 1]);
xlabel('Interval duration (s)');
ylabel('Percent (long)');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 18);

subplot(1,2,2)
hold on

plot(CueInterval_used, Performance_Long1, 'o', 'MarkerFaceColor', colors{1},'MarkerEdgeColor', colors{1}, 'MarkerSize', 10);
plot(StimRange_extra, FitCurve_extra, 'Color', colors{1}, 'linewidth', 2);

plot(CueInterval_used, Performance_Long2, 'o', 'MarkerFaceColor', colors{2},'MarkerEdgeColor', colors{2}, 'MarkerSize', 10);
plot(StimRange_extra, FitCurve2_extra, 'Color', colors{2}, 'linewidth', 2);

plot(CueInterval_used, Performance_Long3, 'o', 'MarkerFaceColor', colors{3},'MarkerEdgeColor', colors{3}, 'MarkerSize', 10);
plot(StimRange_extra, FitCurve3_extra, 'Color', colors{3}, 'linewidth', 2);

xline(1.5, 'k--');

% xlim([0.5 2.5]);
ylim([0 1]);
yticks([0 0.5 1]);
xlabel('Interval duration (s)');
ylabel('Percent (long)');
set(gca, 'TickDir', 'Out', 'TickLength',[0.025 0.025], 'box', 'off', 'FontSize', 18);
