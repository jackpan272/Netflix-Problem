To initialize data generation, I first started with simple cases and built from there.

For the first iteration, I initialized an 5 by 6 matrix (let us denote this matrix A) consisting of nan in every entry, where A_ij represented user i's rating of movie j. 

Note here I did not distinguish the ratings of individual movies but categorized them based on genre (so movies of the same genre will have the same rating); I also started with just one distinct user.

For each row (which represents a user) we randomly choose 3 entries out of 6 (which is the number of columns and also the number of movies in total), insert the user's preference of these movies. This way it simulates the actual problem where only a small portion of the total movies is rated by each individual user.

From here I considered what aspects of the 1000 users by 2000 movies matrix we are currently missing. Here are the different points I thought of:

1.1. How to generate the distributions and the movies. Say we have 2000 movies, and if we categorize each individual movie into some genre and add random noise, it is not very realistic. (I know for the actual problem this step is not important since Netflix supplied the user ratings and data.)

1.2. How to generate the distribution of users. Would we just try to categorize them into genres and add random noise as well? And also how do we ensure the distribution of historical users and movies match that of the new users.

I could not really think of a plausible method to generate random users and movies indistinguishable from a real data set, do I decided to just use the actual data from the original challenge. But now the question shifts to how we sample the data.

To start let us just sample uniformly 1000 users and 2000 movies from the original data set, which I first let codex download the original data locally and then ran a python script to sample it uniformly. 

![Data distribution 1](../images/data_comparison_1.png)

Here we see that the star distribution between the original data and our sample is pretty similar (Note support of movie ratings are 1,2,3,4,5). But on the other side, there are several issues we have to worry about. First, for 10000 random pairs, the percentage of pairs who shared no movies went from 12.5% in the original data to 45.0% in our data set, which means nearest neighbor method may struggle since their are fewer reliable similairities between movies, and that SVD may also struggle because we have less constraints, which we will take into account. 

Also, there are 47 users with no ratings and 761 users with no ratings, which we should replace. Therefore, first we replace the users (rows) with no ratings with those unselected users who have at least rated one movie (uniformly). Then after this, we apply the same procedure on the movies (columns). Note that the order matters here. Since even though the python's rng is pseudorandom, the new users might have a rating on a movie that has zero ratings, and therefore that movie can be kept because it now has one rating. 

![Data distribution 2](../images/data_comparison_2.png)

Now for this sample if we select 10000 random pairs, the percentage of pairs who shared no movies is 29.16% compared to the 9.44% from the original data, which is a substantial improvement from the first iteration. 

Now we should think about how to select the new users. This step is distinct from the original Netflix problem challenge since they withheld movie ratings from almost every individual user but did not release these hidden ratings after the competition, so we cannot replicate the exact problem in our project.

At this stage I selected a 90 10 split, where 90% of the users in our sample are seen as old users; whereas ther other 10% are uniformly chosen within the sample and seen as new users. 



![Data comparison](../images/historical_vs_new_1.png)

Under this comparison, we see that the historical and new data are similarly distributed enough. Therefore, we will start testing different methods on this data, and adjust the sampling if something does not work out as expected.