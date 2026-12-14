Specific features:

2. Avg_overdue: 
    Avg_overdue = mean(date_submitted - date). We want to measure how well the students keep up with deadlines, by measuring the average of when the student submitted relative to the due date of an assignment.
    The downside is that this metric might be misleading if a student submits many assignments both very early and very late. It also may be warped by outliers. Perhaps it would be better to consider early = 0, but I also wanted to capture information about students who submit very early.
    After calculating the average signed difference between submission and due dates, apply sign(x) * ln(1 + abs(x)). This reduces the influence of extreme values while preserving whether submissions were early or late.

3. repeat_student: 
    = 1 if num_of_prev_attempts is > 0. We want to turn this category into a binary, simply because the count of students with > 1 repeats is very low.

4. mean_score: 
    The weighted mean of assessments scored before the midterm cutoff (t = 160). This is perhaps the most important feature since it will measure the student's current progress in the module. The downside here is that perhaps using the weighted mean rather than the regular mean will fail to capture information about students who only focus on the larger assignments and may fall behind on practice by not completing the smaller assignments.

5. Activity-type click counts:
    For each VLE activity type, sum the student's clicks. The retained types are dualpane, externalquiz, forumng, glossary, homepage, oucollaborate, oucontent, ouwiki, page, questionnaire, quiz, resource, subpage, and url. Counts are transformed with ln(1 + count) to reduce skew. Dataplus, folder, htmlactivity, ouelluminate, repeatactivity, and sharedsubpage counts are excluded, due to being sparse. Although this is a loss of information, it is very slight.

6. IMD percentile:
    Convert each imd_band range to its upper bound as a value from 0.10 to 1.00 (for example, 90-100% becomes 1.00). Missing values are filled with the mean IMD percentile for the student's region (or the overall mean if a region has no IMD values). Region is then excluded from model predictors, since I thought that it might not be too relevant past this point.

7. Number_days_interacted:
    Counting the number of unique days on which the student had at VLE clicks. 
    The goal with this metric is to determine the frequency of engagement by the students.



    

