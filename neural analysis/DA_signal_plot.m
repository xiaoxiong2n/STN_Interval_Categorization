%% plot the DA photometry data
%% load data
load('STN_Photometry_PSTH_Sum_All.mat')

pl_color = [0.1294    0.4000    0.6745
    0.2627    0.5765    0.7647
    0.5725    0.7725    0.8706
    0.8196    0.8980    0.9412
    0.9922    0.8588    0.7804
    0.9569    0.6471    0.5098
    0.8392    0.3765    0.3020
    0.6980    0.0941    0.1686];

CueInterval_type = [0.6, 1.05, 1.26, 1.38, 1.62, 1.74, 1.95, 2.4];
ColorMap = bone(128);

%%
for k=1:length(id_all)
    
    FileName = PSTH_Sum_All{id_all(k),3};
    channel = PSTH_Sum_All{id_all(k),4};
    
    CueInterval = PSTH_Sum_All{id_all(k), 5};
    Outcomes = PSTH_Sum_All{id_all(k), 6};
    Choices = PSTH_Sum_All{id_all(k), 7};
    
    psth_1stCue = PSTH_Sum_All{id_all(k), 1};
    psth_2ndCue = PSTH_Sum_All{id_all(k), 8};
    psth_action = PSTH_Sum_All{id_all(k), 9};

    sub_psth_all = [];
    y = [];  y_sem = [];
    trial_num_type = [];
    for ii=1:length(CueInterval_type)
        sub_psth = psth_1stCue(CueInterval==CueInterval_type(ii) & Outcomes==1,:);
        y(ii,:) = mean(sub_psth,1);
        y_sem(ii,:) = std(sub_psth, [], 1)./sqrt(size(sub_psth,1));
        sub_psth_all = [sub_psth_all;sub_psth];
        trial_num_type(ii) = size(sub_psth,1);
    end
    
    trial_num_type_cum = cumsum(trial_num_type);
    trial_num_type_cum2 = [1, trial_num_type_cum(1:end-1)+1];
    
    %% heatmap
    figure('Position', [200 200 600 300],'Name','Outcome plot','numbertitle','off');
    
    subplot(1,2,1);
    hold on;
    imagesc(time,1:size(sub_psth_all,1),sub_psth_all); colormap(ColorMap)
    caxis([-4 8]);
    for ii = 1:length(trial_num_type_cum2)
        plot([CueInterval_type(ii),CueInterval_type(ii)],[trial_num_type_cum2(ii),trial_num_type_cum(ii)],'Color',pl_color(ii,:),'LineWidth',2);
    end
    
    xlim([-1,4]);
    xline(0, 'w', 'LineWidth',1);
    xlabel(['Time (s)'],'FontSize',12);
    ylabel('Trial #','FontSize',12);
    set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
    set(gca,'xlim',[-1,4], 'YDir', 'reverse','ylim',[0.5,size(sub_psth_all,1)+0.5]);
    title('All_intervals','interpreter','none','fontsize',12);
    
    %% line plot
    subplot(1,2,2);
    hold on;
    for ii = 1:length(CueInterval_type)
        AreaPlot(time, y(ii,:)-ii*3, y_sem(ii,:),pl_color(ii,:),0.3,1.5);
        xline(CueInterval_type(ii),'Color',pl_color(ii,:),'linewidth',1);     % Cue Interval Window
    end
    xline(0,'k--','linewidth',1.5); 
    
    xlabel('Time (s)','FontSize',12)
    ylabel('dF (zscore)','FontSize',12)
    xlim([-1,4]);
    set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
    
end
