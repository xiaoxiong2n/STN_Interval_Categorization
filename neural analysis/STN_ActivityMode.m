%% Activity-mode analysis
%%
tem_NeuronSum = dir('NeuronSum_All_FR50ms_*.mat');
pl_color = linspecer(8,'sequential');

for ss_id = 1:numel(tem_NeuronSum)
    
    load(tem_NeuronSum(ss_id).name);

    PSTH_AlignedCorrect_Sum_All = [];
    PSTH_AlignedError_Sum_All = [];
    PSTH_Correct_Sum_All = [];
    PSTH_Error_Sum_All = [];
    PSTH_cue2nd_Correct_Sum_All = [];
    PSTH_cue2nd_Error_Sum_All = [];
    PSTH_action_Correct_Sum_All = [];
    PSTH_action_Error_Sum_All = [];
    
    NeuronSum_All = NeuronSum;
    
    PSTH_AlignedCorrect_Training=nan(size(NeuronSum_All,1),8,52);  PSTH_AlignedCorrect_Test=nan(size(NeuronSum_All,1),8,52);
    PSTH_Correct_Training=nan(size(NeuronSum_All,1),8,100);  PSTH_Correct_Test=nan(size(NeuronSum_All,1),8,100);
    PSTH_cue2nd_Correct_Training=nan(size(NeuronSum_All,1),8,60);  PSTH_cue2nd_Correct_Test=nan(size(NeuronSum_All,1),8,60);
    PSTH_action_Correct_Training=nan(size(NeuronSum_All,1),8,60);  PSTH_action_Correct_Test=nan(size(NeuronSum_All,1),8,60);
    
    PSTH_AlignedError_Training=nan(size(NeuronSum_All,1),8,52);  PSTH_AlignedError_Test=nan(size(NeuronSum_All,1),8,52);
    PSTH_Error_Training=nan(size(NeuronSum_All,1),8,100);  PSTH_Error_Test=nan(size(NeuronSum_All,1),8,100);
    PSTH_cue2nd_Error_Training=nan(size(NeuronSum_All,1),8,60);  PSTH_cue2nd_Error_Test=nan(size(NeuronSum_All,1),8,60);
    PSTH_action_Error_Training=nan(size(NeuronSum_All,1),8,60);  PSTH_action_Error_Test=nan(size(NeuronSum_All,1),8,60);
    
    win_cue1 = [-1,0.3];
    win_cue2 = [-0.3,0.2];
    win_action = [-0.3,0.5];
    win_gap = 0.1;
    
    t0_cue2nd = win_cue1(2) - win_cue2(1) + win_gap;
    t0_action = win_cue1(2) + win_cue2(2) - win_cue2(1) - win_action(1) + 2*win_gap;
    
    base_win = [-1,0];
    pearson_corr = nan(size(NeuronSum_All,1),length(CueInterval_type));
    
    for id_neuron = 1:size(NeuronSum_All,1)
        
        psth = NeuronSum_All{id_neuron,1};
        psth_time = NeuronSum_All{id_neuron,2};
        psth_cue2nd = NeuronSum_All{id_neuron,3};
        psth_time_cue2nd = NeuronSum_All{id_neuron,4};
        psth_action = NeuronSum_All{id_neuron,5};
        psth_time_action = NeuronSum_All{id_neuron,6};
        session_id = NeuronSum_All{id_neuron,7};
        session_name = NeuronSum_All{id_neuron,8};
        CueInterval = NeuronSum_All{id_neuron,9};
        Outcomes = NeuronSum_All{id_neuron,10};
        Choices = NeuronSum_All{id_neuron,11};
        TrialTypes = NeuronSum_All{id_neuron,12};
        disp(['Processing session: ', num2str(session_id),'; unit', num2str(id_neuron)]);
        
        tt_sel_1 = (psth_time>=win_cue1(1) & psth_time<win_cue1(2));
        tt_sel_zero_1 = find(psth_time>=0, 1, 'first');
        tt_sel_2 = (psth_time_cue2nd>=win_cue2(1) & psth_time_cue2nd<win_cue2(2));
        tt_sel_zero_2 = find(psth_time_cue2nd>=0, 1, 'first');
        tt_sel_3 = (psth_time_action>=win_action(1) & psth_time_action<win_action(2));
        tt_sel_zero_3 = find(psth_time_action>=0, 1, 'first');
        
        tt1 = psth_time(tt_sel_1);  tt1_zero=psth_time(tt_sel_zero_1);
        tt2 = psth_time_cue2nd(tt_sel_2) + t0_cue2nd;  tt2_zero=psth_time_cue2nd(tt_sel_zero_2)+t0_cue2nd;
        tt3 = psth_time_action(tt_sel_3) + t0_action;  tt3_zero=psth_time_action(tt_sel_zero_3)+t0_action;
        tt = [tt1, tt2, tt3];
        
        sub_psth1 = psth(:,tt_sel_1);
        sub_psth2 = psth_cue2nd(:,tt_sel_2);
        sub_psth3 = psth_action(:,tt_sel_3);
        sub_psth_all = [sub_psth1, sub_psth2, sub_psth3];
        
        base0 = psth(:, psth_time>base_win(1) & psth_time<base_win(2));
        base = mean(base0,2);
        base_mean = mean(base);
        base_std = std(base);
        if base_std~=0
            psth = (psth - base_mean)./base_std;
            psth_cue2nd = (psth_cue2nd - base_mean)./base_std;
            psth_action = (psth_action - base_mean)./base_std;
            sub_psth_all = (sub_psth_all - base_mean)./base_std;
        else
            psth = psth - base_mean;
            psth_cue2nd = (psth_cue2nd - base_mean);
            psth_action = (psth_action - base_mean);
            sub_psth_all = (sub_psth_all - base_mean);
        end
        
        %% sort psths aligned to 1st cue, 2nd cue, and choice
        for ii=1:length(CueInterval_type)
            sel = (CueInterval == CueInterval_type(ii) & Outcomes==1); % correct trials
            sub_psth_all0 = sub_psth_all(sel,:);
            PSTH_AlignedCorrect_Sum_All(id_neuron,ii,:) = mean(sub_psth_all0,1);
            PSTH_Correct_Sum_All(id_neuron,ii,:) = mean(psth(sel,:),1);
            PSTH_cue2nd_Correct_Sum_All(id_neuron,ii,:) = mean(psth_cue2nd(sel,:),1);
            PSTH_action_Correct_Sum_All(id_neuron,ii,:) = mean(psth_action(sel,:),1);
            
            % calculate correlation coeffients
            sub_trialNum = size(sub_psth_all0,1);
            if sub_trialNum>2
                i_rand_1 = randsample(sub_trialNum, round(.5 * sub_trialNum));
                i_rand_2 = setdiff(1:sub_trialNum, i_rand_1);
                activity1 = mean(sub_psth_all0(i_rand_1,:),1);
                activity2 = mean(sub_psth_all0(i_rand_2,:),1);
                pearson_corr(id_neuron,ii) = corr(activity1', activity2');
            end
            
            sel = (CueInterval == CueInterval_type(ii) & Outcomes==0); % error trials
            sub_psth_all0 = sub_psth_all(sel,:);
            PSTH_AlignedError_Sum_All(id_neuron,ii,:) = mean(sub_psth_all0,1);
            PSTH_Error_Sum_All(id_neuron,ii,:) = mean(psth(sel,:),1);
            PSTH_cue2nd_Error_Sum_All(id_neuron,ii,:) = mean(psth_cue2nd(sel,:),1);
            PSTH_action_Error_Sum_All(id_neuron,ii,:) = mean(psth_action(sel,:),1);
        end
        
        %% split trials into training and test
        for ii=1:length(CueInterval_type)
            sel = (CueInterval == CueInterval_type(ii) & Outcomes==1); % correct trials
            sub_psth_all0 = sub_psth_all(sel,:);
            psth0 = psth(sel,:);
            psth_cue2nd0 = psth_cue2nd(sel,:);
            psth_action0 = psth_action(sel,:);
            i_sort = 1:sum(sel);
            iTraining = randsample(i_sort,round(sum(sel)/2));
            iTest = i_sort(~ismember(i_sort,iTraining));
            
            if length(iTraining)>=1 && length(iTest)>=1
                PSTH_AlignedCorrect_Training(id_neuron,ii,:) = mean(sub_psth_all0(iTraining,:),1);
                PSTH_AlignedCorrect_Test(id_neuron,ii,:) = mean(sub_psth_all0(iTest,:),1)';
                PSTH_Correct_Training(id_neuron,ii,:) = mean(psth0(iTraining,:),1)';
                PSTH_Correct_Test(id_neuron,ii,:) = mean(psth0(iTest,:),1)';
                PSTH_cue2nd_Correct_Training(id_neuron,ii,:) = mean(psth_cue2nd0(iTraining,:),1);
                PSTH_cue2nd_Correct_Test(id_neuron,ii,:) = mean(psth_cue2nd0(iTest,:),1);
                PSTH_action_Correct_Training(id_neuron,ii,:) = mean(psth_action0(iTraining,:),1);
                PSTH_action_Correct_Test(id_neuron,ii,:) = mean(psth_action0(iTest,:),1);
            end
            
            sel = (CueInterval == CueInterval_type(ii) & Outcomes==0); % error trials
            sub_psth_all0 = sub_psth_all(sel,:);
            psth0 = psth(sel,:);
            psth_cue2nd0 = psth_cue2nd(sel,:);
            psth_action0 = psth_action(sel,:);
            i_sort = 1:sum(sel);
            iTraining = randsample(i_sort,round(sum(sel)/2));
            iTest = i_sort(~ismember(i_sort,iTraining));
            
            if length(iTraining)>=1 && length(iTest)>=1
                PSTH_AlignedError_Training(id_neuron,ii,:) = mean(sub_psth_all0(iTraining,:),1);
                PSTH_AlignedError_Test(id_neuron,ii,:) = mean(sub_psth_all0(iTest,:),1);
                PSTH_Error_Training(id_neuron,ii,:) = mean(psth0(iTraining,:),1);
                PSTH_Error_Test(id_neuron,ii,:) = mean(psth0(iTest,:),1);
                PSTH_cue2nd_Error_Training(id_neuron,ii,:) = mean(psth_cue2nd0(iTraining,:),1);
                PSTH_cue2nd_Error_Test(id_neuron,ii,:) = mean(psth_cue2nd0(iTest,:),1);
                PSTH_action_Error_Training(id_neuron,ii,:) = mean(psth_action0(iTraining,:),1);
                PSTH_action_Error_Test(id_neuron,ii,:) = mean(psth_action0(iTest,:),1);
            end
        end
        
    end
    
    %% Activity mode
    neuron_mean = mean(PSTH_AlignedCorrect_Sum_All,[2,3]);
    
    activityAlignedCorrect = reshape(permute(PSTH_AlignedCorrect_Sum_All,[1,3,2]),size(PSTH_AlignedCorrect_Sum_All,1),[]);
    activityAlignedCorrect = activityAlignedCorrect - mean(activityAlignedCorrect,2);
    [u s v] = svd(activityAlignedCorrect');
    v = v(:,1:20);
    proj_allDim = activityAlignedCorrect'*v;
    
    wt = squeeze(mean(PSTH_Correct_Training, 2));
    wt_base = mean(wt(:,psth_time>-0.8 & psth_time<-0.1),2);
    
    % ramping mode
    wt = squeeze(mean(PSTH_cue2nd_Correct_Training,2));
    CD_ramping_mode = mean(wt(:,psth_time_cue2nd>-0.2 & psth_time_cue2nd<0),2) - wt_base;
    
    % choice mode
    wt1 = squeeze(mean(PSTH_cue2nd_Correct_Training(:,4,:),2)); % choose left
    wt2 = squeeze(mean(PSTH_cue2nd_Correct_Training(:,5,:),2)); % choose right
    wt3 = squeeze(mean(PSTH_cue2nd_Error_Training(:,4,:),2)); % choose right
    wt4 = squeeze(mean(PSTH_cue2nd_Error_Training(:,5,:),2)); % choose left
    wt_temp = (wt1+wt4)/2 - (wt2+wt3)/2;
    CD_choice_mode = mean(wt_temp(:,psth_time_action>-0.5 & psth_time_action<0),2);
    
    wt1 = squeeze(mean(PSTH_cue2nd_Correct_Training(:,6:7,:),2)); % choose left
    wt2 = squeeze(mean(PSTH_cue2nd_Error_Training(:,6:7,:),2)); % choose right
    wt_temp = wt2 - wt1;
    CD_choice_mode = mean(wt_temp(:,psth_time_action>-0.5 & psth_time_action<0),2);
    
    % action mode
    wt1 = squeeze(mean(PSTH_action_Correct_Training(:,1:4,:),2)); % choose left
    wt2 = squeeze(mean(PSTH_action_Correct_Training(:,5:8,:),2)); % choose right
    wt3 = squeeze(mean(PSTH_action_Error_Training(:,2:4,:),2)); % choose right
    wt4 = squeeze(mean(PSTH_action_Error_Training(:,5:7,:),2)); % choose left
    wt_temp = (wt1+wt4)/2 - (wt2+wt3)/2;
    CD_action_mode = mean(wt_temp(:,psth_time_action>0.1 & psth_time_action<0.5),2);
    
    wt_outcome = (wt1+wt2)/2 - (wt3+wt4)/2;
    CD_outcome_mode = mean(wt_outcome(:,psth_time_action>0.1 & psth_time_action<0.3),2);
    
    % cue mode
    wt = squeeze(PSTH_Error_Training(:,5,:));
    CD_1stCue_mode = mean(wt(:,psth_time>0 & psth_time<0.2),2) - mean(wt(:,psth_time>-1 & psth_time<0),2);
    
    CD_ramping_mode = CD_ramping_mode/norm(CD_ramping_mode);
    CD_choice_mode = CD_choice_mode/norm(CD_choice_mode);
    CD_action_mode = CD_action_mode/norm(CD_action_mode);
    CD_outcome_mode = CD_outcome_mode/norm(CD_outcome_mode);
    CD_1stCue_mode = CD_1stCue_mode/norm(CD_1stCue_mode);
    orthonormal_basis = Gram_Schmidt_process([CD_ramping_mode CD_choice_mode CD_action_mode CD_outcome_mode CD_1stCue_mode  v]);
    
    % Visualize activity-mode
    DD = PSTH_Correct_Test - wt_base;
    
    DD_projected = [];
    for k = 1:size(orthonormal_basis,2)-20
        basis0 = orthonormal_basis(:,k)';
        for m = 1:size(DD,2)
            temp_DD = squeeze(DD(:,m,:));
            DD_projected(m,:,k) = basis0*temp_DD;
        end
    end
    
    pl_color = linspecer(8,'sequential');
    mode_names = {'ramping', 'choice', 'action', 'outcome', '1st cue'};
    
    for mm=1:size(DD_projected,3)
        
        figure('Position', [200,300,900,400])
        
        hh = [];
        for k=1:size(DD_projected,1)
            
            dd_projected = squeeze(DD_projected(k,:,:));
            
            hh(k) = subplot(2,4,k);
            hold on
            plot(psth_time,dd_projected(:,mm)','Color', pl_color(k,:));
            xline([0, CueInterval_type(k)], 'k--', 'LineWidth', 1);
            
            xlabel('Time (s)');
            ylabel('AU');
            set(gca,'TickDir','out','TickLength',[0.025 0],'FontSize',12,'FontName','Arial','LineWidth',0.75,'FontSize', 12, 'box','off');
        end
 
    end
      
end

