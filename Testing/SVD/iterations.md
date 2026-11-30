To implement SVD decomposition, we first computed a baseline, which is defined as a  user's rating using the movie's historical average and the user's rating adjustment:

$$
\widehat{r}_{ui}^{\,\text{baseline}} = m_i + b_u.
$$

where $m_i$ is movie $i$'s average rating among historical users, 
$b_u$ measures how much higher or lower user $u$ rates compared with the averages of their revealed movies.

If $S_u$ contains the user's revealed movies, then

$$
b_u = \frac{1}{|S_u|}\sum_{i\in S_u}(r_{ui}-m_i).
$$

For example, a movie average of $3.5$ and a user adjustment of $+0.3$ give a baseline prediction of $3.8$.

For our first iterations of SVD, we defined a matrix $E_{ui}=r_{ui}-(m_i+b_u)$ if user $u$ rated movie $i$, the remaining entries are zero, which just means assume the baseline prediction. 

Now with this matrix, we can decompose it using SVD, where $V$ describes some pattern across movies, $U$ is the user's normalized position alond that pattern, and $\Sigma$ is the patterns overall strength.

 And given a new user, we use their baseline to subtract the baseline from their known ratings to obtain residuals. 