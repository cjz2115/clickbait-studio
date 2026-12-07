# Evaluation: mean clickbait-critic score (higher = more clickbait)

| Setup | Mean critic score | Topics |
|---|---|---|
| A) Base distilgpt2 | 0.411 | 20 |
| B) Fine-tuned (1 sample) | 0.699 | 20 |
| C) Fine-tuned + critic rerank (best of 10) | 0.961 | 20 |

## Example outputs

| Topic | Base | Fine-tuned | Fine-tuned + rerank (score) |
|---|---|---|---|
| tennis elbow | Tennis elbow | What Tennis Handlers Look Like For Your Face | Are You Told To Have Tennis The Way You Think About It (1.00) |
| new iphone | 'We need your help!' - http://www.pflip.com/ | 18 New Songs To Tell You About iPhone 4S | 18 New iphones That Will Make You Laugh (1.00) |
| celebrity wedding | clickbait | Are You Celebrity This Year | 23 Celebrities Who Are Famous For Wedding (1.00) |
| stock market | stock market | 16 Stock Market Stocks Are Stunningly Ugly | 19 Stock Market Questions You Should Know This Year (0.85) |
| climate change | In other words, the amount of time the Earth takes to act will differ greatly. We'll all be exposed to this change in the near future. | 21 Things You Should Know Before Going Climate-Free | 19 Climate Change Facts That Will Make You Laugh Every Day (0.96) |
| pizza recipe | "We are here for the best! We've been here for the last 2 months and we're trying to help bring this community together." | This Pizza Recipe Is Your Favorite Meal In The Whole World | Are You A Pizza Guy (1.00) |
| football transfer | @DwayneJScargill | 19 Football Transfer Questions You Should Know About Football Transfer | 21 Football Transfer Questions You Need To Know As A Football Transfer In Your Life (0.89) |
| election results | http://www.washingtonpost.com/2017/04/01/politics-could-be-treat-hillary-clinton/ | Which Election Day Times Should Be Adopted | What Election Results Are You Will Make You Feel (0.98) |
| weight loss | the number one goal in the first week | Is Weight Loss Actually Bad | 17 Weight Loss Tips You Might Enjoy (1.00) |
| movie trailer | ‪#advocacy,‬#sneak. | 24 Movie A Trailer Of "The Walking Dead" Trailer | 17 Movies You Might Only Hear In A Movie Trailer (1.00) |
| cat videos | cat videos | 17 Cat Videos That Are More Like "Buddy" Videos | 17 Cat Videos That Are More Like "Buddy" Videos (1.00) |
| job interview | What is your favorite project from the company? | The Job Interview With John Hoe | How Can You Interview "The Interview With Justin Bieber" (0.99) |
| electric cars | http://electriccars.com/ | What Electric Cars Will Look Like If You Are Electric | 18 Electric Cars That Will Make You More (0.99) |
| space mission | http://www.spaceflight.com/space-space-mission | SpaceX Launches Space Odyssey, Mars Mission | What Spaceflight Can Do For You (0.82) |
| college students | http://news.google.com/search/search?q=US_U_U_U_U_U_U_U_U_ | 11 College Students Arrested After Making Out, Tweeting About Being College Students | Which College Students Are You (1.00) |
| sleep habits | sleep habits, sleep habits, sleep habits, sleep habits, sleep habits, sleep habits, sleep habits, sleep habits, sleep habits, sleep habits, sleep habits | The Life of Sleep-Disliking Tim And Other Sleep-Disliking Bodies | 8 Sleep Habits That Are Your Sleep Habits (1.00) |
| airline delays | airline delays | 23 Airlines Shout Delay In New Jet Times | 19 Airlines Can't Keep Up With The "Airline One" Is A "Fancy Deal" (0.80) |
| social media | facebook | 19 Social Media Tips You'll Never Know When You'll Lose The Social Media Icon | How Many Times You Have Ever Actually Tweeted (1.00) |
| coffee prices | The price of coffee is more than that of anything else. We are not even looking at coffee prices. | 27 Coffee Prices That Are Going Up By 2015 | 23 Coffee Prices That Will Make You Feel More Confident About Your Coffee Prices (0.96) |
| online dating | I love your style! | 24 Online Dating Resources That Will Make You More Confident | 24 Online Dating Resources That Will Make You More Confident (0.99) |
