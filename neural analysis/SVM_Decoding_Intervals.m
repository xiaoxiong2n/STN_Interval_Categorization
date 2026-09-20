%% decoding analysis
%% load data
tem_spike_data = dir('.\data_spike_beh\STN_TN*_202*.mat');

PSTH_All = [];   PSTH_Correct = [];  PSTH_Error = [];
nn_ramp=0;

for session_id = 1:numel(tem_spike_data)
    clearvars -except tem_spike_data session_id PSTH_All PSTH_Correct PSTH_Error nn_ramp
    
    %% Process Bpod events
    load(fullfile(tem_spike_data(session_id).folder, tem_spike_data(session_id).name));
    Bpod_TrialStartTimeStamp = SessionData.TrialStartTimestamp; % Bpod event
    if length(trigger_evt)>length(Bpod_TrialStartTimeStamp)
        trigger_evt = trigger_evt(1:length(Bpod_TrialStartTimeStamp));
    end
        
    TrialTypes = SessionData.TrialTypes;
    RawEvents = SessionData.RawEvents.Trial;
    Outcomes = SessionData.Outcomes;
    TrainingLevel = SessionData.TrialSettings(1).GUI.TrainingLevel;
    CueInterval = SessionData.CueInterval;
    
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
        
        trigger_evt = trigger_evt(trial_sel);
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
    
    for k=1:length(TrialTypes)
        stim_deliver_t = RawEvents{k}.States.StimulusDeliver(1,1);
        stim_onset = RawEvents{k}.States.TrialStart(1,1);
        trial_start_t = trigger_evt(k) - stim_deliver_t + stim_onset;
        CueOnset(k) = stim_deliver_t + trial_start_t;
        
        cue2nd = RawEvents{k}.States.StartCue(1,1);
        CueOffset(k) = cue2nd + trial_start_t;
        
        if ~isnan(Choices(k))
            wait_for_response = RawEvents{k}.States.WaitForResponse(1,1);
            
            punish = RawEvents{k}.States.Punishment(1,1);
            reward = RawEvents{k}.States.Reward(1,1);
            action_t = [punish,reward];
            action_t = action_t(~isnan(action_t));
            
            ActionOnset(k) = action_t + trial_start_t;
        end
    end
    
    %% calculating PSTH
    SDsigma  = 0.05;
    pre = 1;  post = 4;  binsz = 0.05; % 50 ms
    
    NeuronSum = [];
    for id_neuron = 1:numel(spikeTimes)
        nn_ramp = nn_ramp+1;
        % calculate psth
        spike = spikeTimes{id_neuron}';
        [sub_psth,psth_time,trialspx,trialraster] = psthX(spike,CueOffset,SDsigma*1000,'pre',pre*1000,'post',post*1000,'binsz',binsz*1000,'fr',0,'chart',0);
        psth_time=psth_time/1000; % convert to s
        
        % Save the psth data
        for ii=1:length(CueInterval_type)
            sel = (CueInterval == CueInterval_type(ii)); % all trials
            PSTH_All{nn_ramp,ii} = sub_psth(sel,:);
            
            sel = (CueInterval == CueInterval_type(ii) & Outcomes==1); % correct trials
            PSTH_Correct{nn_ramp,ii} = sub_psth(sel,:);
            
            sel = (CueInterval == CueInterval_type(ii) & Outcomes==0); % error trials
            if sum(sel)>0
                PSTH_Error{nn_ramp,ii} = sub_psth(sel,:);
            else
                PSTH_Error{nn_ramp,ii} = [];
            end
        end
        
        disp(['Processing session: ', num2str(session_id),'; unit', num2str(id_neuron)]);
    end
    
end

%%
PSTH_Ramp = PSTH_All(AccumulatorSel,:);
PSTH_None = PSTH_All(~AccumulatorSel,:);

win_interest = [-0.5, 0];
neuron_num_select = 200;
trial_num_select = 15;
trial_num_test = 10;
repeat_nn = 100;

%%
PredictAcc_Ramp = [];
PredictLabels_Ramp = [];

for rep_n = 1:repeat_nn
    id_selected = randsample(size(PSTH_Ramp,1), neuron_num_select);
    
    DataTrain0 = [];  DataTest0 = [];
    for k=1:length(id_selected)
        neuron_temp = PSTH_Ramp(id_selected(k),:);
        
        for jj=1:8
            temp = neuron_temp{jj}(:,psth_time>=win_interest(1) & psth_time<=win_interest(2));
            temp = mean(temp,2);
            
            id_train = randsample(length(temp), trial_num_select);
            id_test0 = setdiff(1:length(temp), id_train)';

            if length(id_test0)>=trial_num_test
                id_test = randsample(id_test0, trial_num_test);
            elseif length(id_test0)>1
                id_test = randsample(id_test0, trial_num_test, true);
            else
                id_test = repmat(id_test0, trial_num_test, 1);
            end
            
            train_select = temp(id_train);
            test_select =temp(id_test);
            
            DataTrain0(k,:,jj) = train_select;
            DataTest0(k,:,jj) = test_select;
        end        
    end
    
    DataTrain = [];  TrainFlag=[];
    DataTest = [];  TestFlag=[];
    for jj=1:8
        DataTrain = [DataTrain;squeeze(DataTrain0(:,:,jj))'];
        TrainFlag = [TrainFlag; jj*ones(size(DataTrain0,2),1)];
        
        DataTest = [DataTest;squeeze(DataTest0(:,:,jj))'];
        TestFlag = [TestFlag; jj*ones(size(DataTest0,2),1)];
    end
    
    t = templateSVM('Standardize',true);
    Mdl = fitcecoc(DataTrain,TrainFlag,'Learners',t,'ClassNames',{'1','2','3','4','5','6','7','8'});
    CVMdl = crossval(Mdl);
    genError = kfoldLoss(CVMdl);
    
    [label0,score] = predict(Mdl,DataTest);
    label = cellfun(@str2double, label0);
    Accuracy = mean(label==TestFlag);
    
    PredictAcc_Ramp(rep_n,1) = 1-genError;
    PredictAcc_Ramp(rep_n,2) = Accuracy;
    
    PredictLabels_Ramp = [PredictLabels_Ramp; [TestFlag, label]];
    
    disp(['Repeating number: ', num2str(rep_n)])
end

%%
PredictAcc_None = [];
PredictLabels_None = [];

for rep_n = 1:repeat_nn
    id_selected = randsample(size(PSTH_None,1), neuron_num_select);
    
    DataTrain0 = [];  DataTest0 = [];
    for k=1:length(id_selected)
        neuron_temp = PSTH_None(id_selected(k),:);
        
        for jj=1:8
            temp = neuron_temp{jj}(:,psth_time>=win_interest(1) & psth_time<=win_interest(2));
            temp = mean(temp,2);
            
            id_train = randsample(length(temp), trial_num_select);
            id_test0 = setdiff(1:length(temp), id_train)';

            if length(id_test0)>=trial_num_test
                id_test = randsample(id_test0, trial_num_test);
            elseif length(id_test0)>1
                id_test = randsample(id_test0, trial_num_test, true);
            else
                id_test = repmat(id_test0, trial_num_test, 1);
            end
            
            train_select = temp(id_train);
            test_select =temp(id_test);
            
            DataTrain0(k,:,jj) = train_select;
            DataTest0(k,:,jj) = test_select;
        end        
    end
    
    DataTrain = [];  TrainFlag=[];
    DataTest = [];  TestFlag=[];
    for jj=1:8
        DataTrain = [DataTrain;squeeze(DataTrain0(:,:,jj))'];
        TrainFlag = [TrainFlag; jj*ones(size(DataTrain0,2),1)];
        
        DataTest = [DataTest;squeeze(DataTest0(:,:,jj))'];
        TestFlag = [TestFlag; jj*ones(size(DataTest0,2),1)];
    end
    
    t = templateSVM('Standardize',true);
    Mdl = fitcecoc(DataTrain,TrainFlag,'Learners',t,'ClassNames',{'1','2','3','4','5','6','7','8'}); %  Mdl = fitcecoc(X,Y);
    CVMdl = crossval(Mdl);
    genError = kfoldLoss(CVMdl);
    
    [label0,score] = predict(Mdl,DataTest);
    label = cellfun(@str2double, label0);
    Accuracy = mean(label==TestFlag);
    
    PredictAcc_None(rep_n,1) = 1-genError;
    PredictAcc_None(rep_n,2) = Accuracy;
    PredictLabels_None = [PredictLabels_None; [TestFlag, label]];
    
    disp(['Repeating number: ', num2str(rep_n)])
    
end

%%
PredictAcc_shuffle = [];
PredictLabels_shuffle = [];

for rep_n = 1:repeat_nn
    id_selected = randsample(size(PSTH_Ramp,1), neuron_num_select);
    
    DataTrain0 = [];  DataTest0 = [];
    for k=1:length(id_selected)
        neuron_temp = PSTH_Ramp(id_selected(k),:);
        
        for jj=1:8
            temp = neuron_temp{jj}(:,psth_time>=win_interest(1) & psth_time<=win_interest(2));
            temp = mean(temp,2);
            
            id_train = randsample(length(temp), trial_num_select);
            id_test0 = setdiff(1:length(temp), id_train)';

            if length(id_test0)>=trial_num_test
                id_test = randsample(id_test0, trial_num_test);
            elseif length(id_test0)>1
                id_test = randsample(id_test0, trial_num_test, true);
            else
                id_test = repmat(id_test0, trial_num_test, 1);
            end
            
            train_select = temp(id_train);
            test_select =temp(id_test);
            
            DataTrain0(k,:,jj) = train_select;
            DataTest0(k,:,jj) = test_select;
        end        
    end
    
    DataTrain = [];  TrainFlag=[];
    DataTest = [];  TestFlag=[];
    for jj=1:8
        DataTrain = [DataTrain;squeeze(DataTrain0(:,:,jj))'];
        TrainFlag = [TrainFlag; jj*ones(size(DataTrain0,2),1)];
        
        DataTest = [DataTest;squeeze(DataTest0(:,:,jj))'];
        TestFlag = [TestFlag; jj*ones(size(DataTest0,2),1)];
    end
    
    % shuffle the label
    TrainFlag = randsample(TrainFlag, length(TrainFlag));
    TestFlag = randsample(TestFlag, length(TestFlag));
    
    t = templateSVM('Standardize',true);
    Mdl = fitcecoc(DataTrain,TrainFlag,'Learners',t,'ClassNames',{'1','2','3','4','5','6','7','8'}); %  Mdl = fitcecoc(X,Y);
    CVMdl = crossval(Mdl);
    genError = kfoldLoss(CVMdl);
    
    [label0,score] = predict(Mdl,DataTest);
    label = cellfun(@str2double, label0);
    Accuracy = mean(label==TestFlag);
    
    PredictAcc_shuffle(rep_n,1) = 1-genError;
    PredictAcc_shuffle(rep_n,2) = Accuracy;
    PredictLabels_shuffle = [PredictLabels_shuffle; [TestFlag, label]];
    
    disp(['Repeating number: ', num2str(rep_n)])
end

pval = ranksum(PredictAcc_Ramp(:,1), PredictAcc_None(:,1));

%% Plot
cc = [0 0.2 0.8
    0.8 0.2 0];

B = PredictAcc_Ramp(:,1)*100;
C = PredictAcc_None(:,1)*100;
D = PredictAcc_shuffle(:,1)*100;

figure('Position', [200,300,300,400])
hold on

bplot(B,1,'nomean','nooutliers','barwidth',0.5);
bplot(C,2,'nomean','nooutliers','barwidth',0.5);
bplot(D,3,'nomean','nooutliers','barwidth',0.5);
yline(12.5,'k--');

xticks(1:3);
xticklabels({'Ramp', 'Non-ramp', 'Shuffle'});

ylabel('Accuracy (%)');
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',16,'FontName','Arial','LineWidth',0.75,'box','off');
set(gca, 'ylim', [0,50]);
xlim([0.25,3.75])

%%
ErrorDistance_Ramp0 = abs(PredictLabels_Ramp(:,1)-PredictLabels_Ramp(:,2));
ErrorDistance_Ramp = arrayfun(@(x) mean(ErrorDistance_Ramp0(x:x+80-1)),1:80:length(ErrorDistance_Ramp0));

ErrorDistance_None0 = abs(PredictLabels_None(:,1)-PredictLabels_None(:,2));
ErrorDistance_None = arrayfun(@(x) mean(ErrorDistance_None0(x:x+80-1)),1:80:length(ErrorDistance_None0));

ErrorDistance_Shuffle0 = abs(PredictLabels_shuffle(:,1)-PredictLabels_shuffle(:,2));
ErrorDistance_Shuffle = arrayfun(@(x) mean(ErrorDistance_Shuffle0(x:x+80-1)),1:80:length(ErrorDistance_Shuffle0));

B = ErrorDistance_Ramp;
C = ErrorDistance_None;
D = ErrorDistance_Shuffle;

figure('Position', [200,300,300,400])
hold on

T = bplot(B,1,'nomean','nooutliers','barwidth',0.5);
T = bplot(C,2,'nomean','nooutliers','barwidth',0.5);
T = bplot(D,3,'nomean','nooutliers','barwidth',0.5);

xticks(1:3);
xticklabels({'Ramp', 'Non-ramp', 'Shuffle'});

ylabel('Error distance (rank)');
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',16,'FontName','Arial','LineWidth',0.75,'box','off');
xlim([0.25,3.75])

%% categorical decoding
AAA0 = PredictLabels_Ramp;
AAA = nan(size(AAA0));
AAA(AAA0<5) = 1;   AAA(AAA0>=5) = 2;
ErrorDistance_All0 = (AAA(:,1)==AAA(:,2));
ErrorDistance_Ramp = arrayfun(@(x) mean(ErrorDistance_All0(x:x+80-1)),1:80:length(ErrorDistance_All0));

AAA0 = PredictLabels_None;
AAA = nan(size(AAA0));
AAA(AAA0<5) = 1;   AAA(AAA0>=5) = 2;
ErrorDistance_All0 = (AAA(:,1)==AAA(:,2));
ErrorDistance_None = arrayfun(@(x) mean(ErrorDistance_All0(x:x+80-1)),1:80:length(ErrorDistance_All0));

AAA0 = PredictLabels_shuffle;
AAA = nan(size(AAA0));
AAA(AAA0<5) = 1;   AAA(AAA0>=5) = 2;
ErrorDistance_All0 = (AAA(:,1)==AAA(:,2));
ErrorDistance_Shuffle = arrayfun(@(x) mean(ErrorDistance_All0(x:x+80-1)),1:80:length(ErrorDistance_All0));

B = ErrorDistance_Ramp*100;
C = ErrorDistance_None*100;
D = ErrorDistance_Shuffle*100;

figure('Position', [200,300,300,400])
hold on

T = bplot(B,1,'nomean','nooutliers','barwidth',0.5);
T = bplot(C,2,'nomean','nooutliers','barwidth',0.5);
T = bplot(D,3,'nomean','nooutliers','barwidth',0.5);
yline(50,'k--');

xticks(1:3);
xticklabels({'Ramp', 'Non-ramp', 'Shuffle'});

ylabel('Accuracy (cate)');
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',16,'FontName','Arial','LineWidth',0.75,'box','off');
xlim([0.25,3.75])

%%
MatrixPred_Ramp = [];
AAA = PredictLabels_Ramp;
for k=1:8
    sel = AAA(AAA(:,1)==k,:);    
    for ii=1:8
        MatrixPred_Ramp(k,ii) = sum(sel(:,2)==ii)/size(sel,1);        
    end    
end

MatrixPred_None = [];
AAA = PredictLabels_None;
for k=1:8
    sel = AAA(AAA(:,1)==k,:);    
    for ii=1:8
        MatrixPred_None(k,ii) = sum(sel(:,2)==ii)/size(sel,1);        
    end    
end

MatrixPred_Shuffle = [];
AAA = PredictLabels_shuffle;
for k=1:8
    sel = AAA(AAA(:,1)==k,:);    
    for ii=1:8
        MatrixPred_Shuffle(k,ii) = sum(sel(:,2)==ii)/size(sel,1);        
    end    
end

c_range = [0, 0.6];
cMap = hot(128);

figure('Position', [200,300,600,600])
subplot(2,2,1)
hold on
imagesc(MatrixPred_Ramp,c_range);
xlabel('Actual intervals');
ylabel('Predicted intervals');
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'box','off',...
    'XTick',[],'YTick',[],'YDir','normal');
axis equal tight;
title('Ramping neurons')

subplot(2,2,2)
hold on
imagesc(MatrixPred_None,c_range);
xlabel('Actual intervals');
ylabel('Predicted intervals');
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'box','off',...
    'XTick',[],'YTick',[],'YDir','normal');
axis equal tight;
title('Non-ramping')

subplot(2,2,3)
hold on
imagesc(MatrixPred_Shuffle,c_range);
xlabel('Actual intervals');
ylabel('Predicted intervals');
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'box','off',...
    'XTick',[],'YTick',[],'YDir','normal');
axis equal tight;
title('Shuffle')

%%
RankChoosenP_Ramp = [];
AAA = PredictLabels_Ramp;
for k=1:8
    sel = AAA(AAA(:,1)==k,:);    
    for dist=0:7
        rank_search0 = [k+dist, k-dist];
        rank_search = intersect([1:8],rank_search0);
        searched_temp = ismember(sel(:,2), rank_search);
        RankChoosenP_Ramp(k,dist+1) = sum(searched_temp)/size(sel,1);        
    end    
end

RankChoosenP_None = [];
AAA = PredictLabels_None;
for k=1:8
    sel = AAA(AAA(:,1)==k,:);    
    for dist=0:7
        rank_search0 = [k+dist, k-dist];
        rank_search = intersect([1:8],rank_search0);
        searched_temp = ismember(sel(:,2), rank_search);
        RankChoosenP_None(k,dist+1) = sum(searched_temp)/size(sel,1);        
    end    
end

RankChoosenP_Shuffle = [];
AAA = PredictLabels_shuffle;
for k=1:8
    sel = AAA(AAA(:,1)==k,:);    
    for dist=0:7
        rank_search0 = [k+dist, k-dist];
        rank_search = intersect([1:8],rank_search0);
        searched_temp = ismember(sel(:,2), rank_search);
        RankChoosenP_Shuffle(k,dist+1) = sum(searched_temp)/size(sel,1);        
    end    
end

y = [];
y{1} = mean(RankChoosenP_Ramp,1);
y_sem{1} = std(RankChoosenP_Ramp,[],1)/sqrt(size(RankChoosenP_Ramp,1));
y{2} = mean(RankChoosenP_None,1);
y_sem{2} = std(RankChoosenP_None,[],1)/sqrt(size(RankChoosenP_None,1));
y{3} = mean(RankChoosenP_Shuffle,1);
y_sem{3} = std(RankChoosenP_Shuffle,[],1)/sqrt(size(RankChoosenP_Shuffle,1));

cc = [0.6 0.8 0.4
    0.2 0.6 0.8
    0.8 0.2 0.2
    0.5 0.5 0.5
    ];

figure('Position', [200,300,350,300])
hold on

for k=1:3   
    errorbar(0:4, y{k}(1:5), y_sem{k}(1:5), 'ok', 'MarkerFaceColor', cc(k,:), 'MarkerSize', 10, 'Color', cc(k,:),'CapSize',0, ...
    'LineWidth',2);
    plot(0:4, y{k}(1:5), 'Color', cc(k,:), 'linewidth', 2);  
end

xlim([-0.5 4.5]);
xlabel('Rank distance');
ylabel('Decoded (%)');
set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'box','off');
