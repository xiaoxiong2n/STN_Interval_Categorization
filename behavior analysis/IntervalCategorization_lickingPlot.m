%% Time interval licking data analysis
%% Pool the data from different mice
tem_spike_data = dir('*_IntervalTiming*.mat');

LeftPortID = 5; % port ID of left reward
RightPortID = 6; % port ID of right reward
LeftLickPort = ['Port',num2str(LeftPortID),'In'];
RightLickPort = ['Port',num2str(RightPortID),'In'];

BehaviorTimePoints_All = [];
LickSum_All = [];
action_delay = [];
Lick_PSTH_All = [];

TimeToShow = [-1, 4];
t_bin = 0.2;
time = TimeToShow(1):t_bin:TimeToShow(2);
time2 = time(1:end-1)+t_bin/2;

Lick_PSTH_All_mean = nan(numel(tem_spike_data), 8, 4, length(time2));

choice_type = [1, 2];
outcome_type = [0, 1];

for session_id = 1:numel(tem_spike_data)
    clearvars -except tem_spike_data NeuronSum_All session_id BehaviorTimePoints_All action_delay LickSum_All ...
        Lick_PSTH_All t_bin time time2 TimeToShow outcome_type Lick_PSTH_All_mean
    
    %% load the data
    load(tem_spike_data(session_id).name);
    disp(['Processing session name: ', tem_spike_data(session_id).name]);
    session_name = tem_spike_data(session_id).name(1:end-4);
    
    %%
    TrialTypes = SessionData.TrialTypes;
    RawEvents = SessionData.RawEvents.Trial;
    Outcomes = SessionData.Outcomes;
    TrainingLevel = SessionData.TrialSettings(1).GUI.TrainingLevel;
    CueInterval = SessionData.CueInterval;
    
    %% Licking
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
    
    if sum(Outcomes==2)>0
        trial_sel = (Outcomes==0 | Outcomes==1);
        TrialTypes = TrialTypes(trial_sel);
        RawEvents = RawEvents(trial_sel);
        Outcomes = Outcomes(trial_sel);
        CueInterval = CueInterval(trial_sel);
        Choices = Choices(trial_sel);
    end
    
    CueInterval_type = unique(CueInterval);
    CueOnset = nan(length(TrialTypes),1);
    CueOffset = nan(length(TrialTypes),1);
    ActionOnset = nan(length(TrialTypes),1);
    LickSum = cell(length(TrialTypes),2);
    Left_Lick_PSTH = zeros(length(TrialTypes),length(time2));
    Right_Lick_PSTH = zeros(length(TrialTypes),length(time2));
    
    for k=1:length(TrialTypes)
        stim_deliver_t = RawEvents{k}.States.StimulusDeliver(1,1);
        CueOnset(k) = 0;
        
        lick_event = RawEvents{k}.Events;
        
        cue2nd = RawEvents{k}.States.StartCue(1,1);
        CueOffset(k) = cue2nd - stim_deliver_t;
        
        if ~isnan(Choices(k))
            wait_for_response = RawEvents{k}.States.WaitForResponse(1,1);
            
            punish = RawEvents{k}.States.Punishment(1,1);
            reward = RawEvents{k}.States.Reward(1,1);
            action_t = [punish,reward];
            action_t = action_t(~isnan(action_t));
            
            ActionOnset(k) = action_t -stim_deliver_t;
        end
        
        %% Licking events
        LeftLick = [];
        RightLick = [];
        
        if isfield(lick_event,LeftLickPort)
            evaltext = ['lick_on = lick_event.',LeftLickPort,';'];
            eval(evaltext);
            
            lick_on_00 = true(size(lick_on));
            for mm=1:length(lick_on)
                if mm>1 && lick_on(mm)-lick_on(mm-1)<0.02
                    lick_on_00(mm)=0;
                end
            end
            lick_on = lick_on(lick_on_00) - stim_deliver_t;
            a = histc(lick_on,time);
            Left_Lick_PSTH(k,:) = a(1:end-1)/t_bin;
            LeftLick = lick_on;
        end
        
        if isfield(lick_event,RightLickPort)
            evaltext = ['lick_on = lick_event.',RightLickPort,';'];
            eval(evaltext);
            
            lick_on_00 = true(size(lick_on));
            for mm=1:length(lick_on)
                if mm>1 && lick_on(mm)-lick_on(mm-1)<0.02
                    lick_on_00(mm)=0;
                end
            end
            lick_on = lick_on(lick_on_00) - stim_deliver_t;
            a = histc(lick_on,time);
            Right_Lick_PSTH(k,:) = a(1:end-1)/t_bin;
            RightLick = lick_on;
        end
        
        LickSum{k,1} = LeftLick;
        LickSum{k,2} = RightLick;
        
    end
    
    %% sort trials
    sel = cell(length(CueInterval_type), length(outcome_type));
    
    for ii=1:length(CueInterval_type)
        for jj=1:length(outcome_type) % outcome (0, 1)
            sub_sel = find(CueInterval==CueInterval_type(ii) & Outcomes==outcome_type(jj));
            sel{ii, jj} = sub_sel';
        end
    end
    
    %% Visualize licking psths
    figure('Position', [100 100 900 800]);
    
    for ii=1:length(CueInterval_type)
        
        sub_sel = sel{ii, 2};
        subplot(4,4,ii)
        hold on
        
        if ~isempty(sub_sel)
            A = Left_Lick_PSTH(sub_sel,:);
            y1 = mean(A,1);
            y1_sem = std(A,[],1)/sqrt(size(A,1));
            
            B = Right_Lick_PSTH(sub_sel,:);
            y2 = mean(B,1);
            y2_sem = std(B,[],1)/sqrt(size(B,1));
            
            AreaPlot(time2, y1, y1_sem, 'b',0.4,1);
            AreaPlot(time2, y2, y2_sem, 'm',0.4,1);
            
            Lick_PSTH_All_mean(session_id, ii, 1, :) = y1;
            Lick_PSTH_All_mean(session_id, ii, 2, :) = y2;
        end
        xline([0, CueInterval_type(ii)], 'k--', 'LineWidth', 1);
        xlabel('Time - CS (s)','FontSize', 12)
        ylabel('Lick (Hz)','FontSize', 12)
        set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
        xlim([-1,4]);  ylim([0,15]);
        title('Correct trials','FontSize', 10);
        
        sub_sel = sel{ii, 1};
        subplot(4,4,ii+8)
        hold on
        
        if ~isempty(sub_sel)
            A = Left_Lick_PSTH(sub_sel,:);
            y1 = mean(A,1);
            y1_sem = std(A,[],1)/sqrt(size(A,1));
            
            B = Right_Lick_PSTH(sub_sel,:);
            y2 = mean(B,1);
            y2_sem = std(B,[],1)/sqrt(size(B,1));
            
            AreaPlot(time2, y1, y1_sem, 'b',0.4,1);
            AreaPlot(time2, y2, y2_sem, 'm',0.4,1);
            
            Lick_PSTH_All_mean(session_id, ii, 3, :) = y1;
            Lick_PSTH_All_mean(session_id, ii, 4, :) = y2;
        end
        xline([0, CueInterval_type(ii)], 'k--', 'LineWidth', 1);
        xlabel('Time - CS (s)','FontSize', 12)
        ylabel('Lick (Hz)','FontSize', 12)
        set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
        xlim([-1,4]);  ylim([0,15]);
        title('Error trials','FontSize', 10);
    end
    
    %% calculating relative behavioral time points
    LickSum_All{session_id,1} = LickSum(:,1);
    LickSum_All{session_id,2} = LickSum(:,2);
    Lick_PSTH_All{session_id,1} = Left_Lick_PSTH;
    Lick_PSTH_All{session_id,2} = Right_Lick_PSTH;
    action_delay(session_id) = mean(ActionOnset - CueOffset);
    BehaviorTimePoints_All = [BehaviorTimePoints_All; [CueOnset, CueOffset, ActionOnset, ones(size(CueOnset))*session_id]];
    
end

%% plot summary psth
figure('Position', [100 100 900 800]);

for ii=1:length(CueInterval_type)
    
    subplot(4,4,ii)
    hold on
    A = squeeze(Lick_PSTH_All_mean(:,ii,1,:));
    y1 = mean(A,1,'omitnan');
    y1_sem = std(A,[],1,'omitnan')/sqrt(size(A,1));
    B = squeeze(Lick_PSTH_All_mean(:,ii,2,:));
    y2 = mean(B,1,'omitnan');
    y2_sem = std(B,[],1,'omitnan')/sqrt(size(B,1));
    
    AreaPlot(time2, y1, y1_sem, 'b',0.4,1);
    AreaPlot(time2, y2, y2_sem, 'm',0.4,1);
        
    xline([0, CueInterval_type(ii)], 'k--', 'LineWidth', 1);
    xlabel('Time - CS (s)','FontSize', 12)
    ylabel('Lick (Hz)','FontSize', 12)
    set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
    xlim([-1,4]);  ylim([0,12]);
    title('Correct trials','FontSize', 10);
    
    subplot(4,4,ii+8)
    hold on
    A = squeeze(Lick_PSTH_All_mean(:,ii,3,:));
    y1 = mean(A,1,'omitnan');
    y1_sem = std(A,[],1,'omitnan')/sqrt(size(A,1));
    B = squeeze(Lick_PSTH_All_mean(:,ii,4,:));
    y2 = mean(B,1,'omitnan');
    y2_sem = std(B,[],1,'omitnan')/sqrt(size(B,1));
    
    AreaPlot(time2, y1, y1_sem, 'b',0.4,1);
    AreaPlot(time2, y2, y2_sem, 'm',0.4,1);
    
    xline([0, CueInterval_type(ii)], 'k--', 'LineWidth', 1);
    xlabel('Time - CS (s)','FontSize', 12)
    ylabel('Lick (Hz)','FontSize', 12)
    set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
    xlim([-1,4]);  ylim([0,12]);
    title('Error trials','FontSize', 10);
end

%%
figure('Position', [100 100 900 800]);

for ii=1:length(CueInterval_type)
    
    subplot(4,4,ii)
    hold on
    A = squeeze(Lick_PSTH_All_mean(2:2:end,ii,1,:));
    y1 = mean(A,1,'omitnan');
    y1_sem = std(A,[],1,'omitnan')/sqrt(size(A,1));
    B = squeeze(Lick_PSTH_All_mean(2:2:end,ii,2,:));
    y2 = mean(B,1,'omitnan');
    y2_sem = std(B,[],1,'omitnan')/sqrt(size(B,1));
    
    AreaPlot(time2, y1, y1_sem, 'b',0.4,1);
    AreaPlot(time2, y2, y2_sem, 'm',0.4,1);
        
    xline([0, CueInterval_type(ii)], 'k--', 'LineWidth', 1);
    xlabel('Time - CS (s)','FontSize', 12)
    ylabel('Lick (Hz)','FontSize', 12)
    set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
    xlim([-1,4]);  ylim([0,12]);
    title('Pre (correct)','FontSize', 10);
   
end

for ii=1:length(CueInterval_type)
    
    subplot(4,4,ii+8)
    hold on
    A = squeeze(Lick_PSTH_All_mean(1:2:end,ii,1,:));
    y1 = mean(A,1,'omitnan');
    y1_sem = std(A,[],1,'omitnan')/sqrt(size(A,1));
    B = squeeze(Lick_PSTH_All_mean(1:2:end,ii,2,:));
    y2 = mean(B,1,'omitnan');
    y2_sem = std(B,[],1,'omitnan')/sqrt(size(B,1));
    
    AreaPlot(time2, y1, y1_sem, 'b',0.4,1);
    AreaPlot(time2, y2, y2_sem, 'm',0.4,1);
        
    xline([0, CueInterval_type(ii)], 'k--', 'LineWidth', 1);
    xlabel('Time - CS (s)','FontSize', 12)
    ylabel('Lick (Hz)','FontSize', 12)
    set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
    xlim([-1,4]);  ylim([0,12]);
    title('Post (correct)','FontSize', 10);
   
end

%%
figure('Position', [100 100 900 400]);

for ii=1:4
    
    subplot(2,4,ii)
    hold on
    A = squeeze(Lick_PSTH_All_mean(2:2:end,ii,1,:));
    y1 = mean(A,1,'omitnan');
    y1_sem = std(A,[],1,'omitnan')/sqrt(size(A,1));
    
    B = squeeze(Lick_PSTH_All_mean(1:2:end,ii,1,:));
    y2 = mean(B,1,'omitnan');
    y2_sem = std(B,[],1,'omitnan')/sqrt(size(B,1));
    
    AreaPlot(time2, y1, y1_sem, 'b',0.4,1);
    AreaPlot(time2, y2, y2_sem, 'm',0.4,1);
        
    xline([0, CueInterval_type(ii)], 'k--', 'LineWidth', 1);
    xlabel('Time - CS (s)','FontSize', 12)
    ylabel('Lick (Hz)','FontSize', 12)
    set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
    xlim([-1,4]);  ylim([0,15]);
    title('Pre-Post','FontSize', 10);
   
end

for ii=5:8
    
    subplot(2,4,ii)
    hold on    
    A = squeeze(Lick_PSTH_All_mean(2:2:end,ii,2,:));
    y1 = mean(A,1,'omitnan');
    y1_sem = std(A,[],1,'omitnan')/sqrt(size(B,1));
    
    B = squeeze(Lick_PSTH_All_mean(1:2:end,ii,2,:));
    y2 = mean(B,1,'omitnan');
    y2_sem = std(B,[],1,'omitnan')/sqrt(size(B,1));
    
    AreaPlot(time2, y1, y1_sem, 'b',0.4,1);
    AreaPlot(time2, y2, y2_sem, 'm',0.4,1);
        
    xline([0, CueInterval_type(ii)], 'k--', 'LineWidth', 1);
    xlabel('Time - CS (s)','FontSize', 12)
    ylabel('Lick (Hz)','FontSize', 12)
    set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
    xlim([-1,4]);  ylim([0,15]);
    title('Pre-Post','FontSize', 10);
   
end
