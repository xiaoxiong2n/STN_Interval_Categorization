%% load data
load('STN_Photometry_PSTH_Sum_All.mat')

cc = colorGradient([0.3804    0.6392    0.8627],[0.0549    0.1216   1],8); % gradient color
pl_color = [0.8 0.2 0
    0.5 0.5 0.5
    0 0.2 0.8];

%% plot photometry
psth0 = nan(size(PSTH_Sum_All,1), 3, length(time));
record_side = cell2mat(PSTH_Sum_All(:,4));

for k=1:size(PSTH_Sum_All,1)
    
    CueInterval = PSTH_Sum_All{k, 5};
    Outcomes = PSTH_Sum_All{k, 6};
    Choices = PSTH_Sum_All{k, 7};
    
    psth_1stCue = PSTH_Sum_All{k, 1};
    psth_2ndCue = PSTH_Sum_All{k, 8};
    psth_action = PSTH_Sum_All{k, 9};
    
    sel = (Outcomes==1);
    psth0(k,1,:) = mean(psth_1stCue(sel,:),1,'omitnan');
    psth0(k,2,:) = mean(psth_2ndCue(sel,:),1,'omitnan');
    psth0(k,3,:) = mean(psth_action(sel,:),1,'omitnan');
    
end

figure('Position', [200,400, 300,250])
hold on

for k=1:3
    sub_psth1 = squeeze(psth0(:,k,:));
    y1 = mean(sub_psth1,1,'omitnan');
    y1_sem = std(sub_psth1, [], 1,'omitnan')./sqrt(size(sub_psth1,1));
    AreaPlot(time,y1,y1_sem,pl_color(k,:));
end

xline([0], 'k--', 'LineWidth',1);
xlim([-0.5,1]);
ylim([-0.5,8]);
xlabel(['Time (s)'],'FontSize',12);
ylabel('dF (zscore)','FontSize',12);
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
