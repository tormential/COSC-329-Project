Specific features:

1. Avg_overdue: 
    = mean(date_submitted - date). I wanted to measure how well the students keep up with deadlines, by measuring the average of when the student submitted relative to the due date of an assignment. The downside is that this metric might be misleading if a student submits many assignments both very early and very late. It also may be warped by outliers. Perhaps it would be better to consider early = 0, but I also wanted to capture information about students who submit very early.
    After calculation, transform with sign(x) * ln(1 + abs(x)). This is to reduce the influence of outliers.

2. repeat_student: 
    = 1 if num_of_prev_attempts is > 0. I wanted to turn this category into a binary, simply because the count of students with > 1 repeats is very low.

3. mean_score: 
    = the weighted mean of assessments scored before the midterm cutoff. This is perhaps the most important feature since it will measure the student's current progress in the module. The downside here is that perhaps using the weighted mean rather than the regular mean will fail to capture information about students who only focus on the larger assignments and may fall behind on practice by not completing the smaller assignments.

4. Activity click counts:
    = the sum of the student's clicks for each VLE activity type. The retained types are dualpane, externalquiz, forumng, glossary, homepage, oucollaborate, oucontent, ouwiki, page, questionnaire, quiz, resource, subpage, and url. Counts are transformed with ln(1 + count) to reduce skew. Dataplus, folder, htmlactivity, ouelluminate, repeatactivity, and sharedsubpage counts are excluded, due to being sparse. Although this is a loss of information, it is slight and outweighed by the benefits to reducing the complexity of the feature matrix.

5. IMD percentile:
    =  upper bound of each imd_band as a value from 0.10 to 1.00 (for example, 90-100% becomes 1.00). Missing values are filled with the mean IMD percentile for the student's region (or the overall mean if a region has no IMD values). Region is then excluded from model predictors, since I thought that it might not be too relevant past this point.

6. Number_days_interacted:
    = the number of unique days on which the student had at VLE clicks. 
    The goal with this metric is to determine the frequency of engagement by the students.

7. assess_count:     
    = count of the student's submitted assessments. Students with no submitted assessment records have a value of 0. This distinguishes having no assessment data from receiving a score of 0.  
    
8. count:     
    = the count of the student's VLE interactions. This is the count of seperate records, not the total number of clicks. This metric was transformed with ln(1 + count), because skew was a significant issue.

9. studied_credits:     
    = the quantity of studied credits for a student. Again, transformed with ln(1 + studied_credits) to handle skew. This metric should indicate the size of a student's workload, although it doesn't capture how difficult the courses are.


    

