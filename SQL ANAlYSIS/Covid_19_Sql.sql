Create database covid_19;
use covid_19;

Select * from covid_19_cleaned;


-- Q.1 Which country has the highest total COVID-19 cases?
select Country, SUM(Cases) AS Total_Cases
from covid_19_cleaned
group by  Country 
order by  Total_Cases DESC
limit 1;

-- Q.2 Which country has the lowest total deaths?
select Country, SUM(Deaths) AS Total_deaths
from covid_19_cleaned
group by  Country
order by  sum(Deaths) asc
limit 1;

-- Q.3 What is the total number of cases, deaths and recovered worldwide?
select sum(Cases) as Total_cases,
sum(deaths)as Total_Deaths,
sum(recovered) as Total_Recovered
from covid_19_cleaned;

-- Q.4 How many records fall under each risk level (Yes, No)?
select Risk,count(*) as Total_records
from covid_19_cleaned
group by Risk;

-- Q.5 Find the top 5 countries with the most active cases.
Select Country,sum(Active) as most_active_case
from covid_19_cleaned
group by country
order by sum(Active) desc
limit 5;

-- Q.6 Find the average active cases for each risk level.
select Risk, avg(Active) as avg_active_cases
from covid_19_cleaned
group by Risk;

-- Q.7 Show all yes-risk records where active cases are above the overall average.
select * from covid_19_cleaned 
where Risk = "Yes" And 
Active < (select avg(Active) from covid_19_cleaned);

-- Q.8 Which country has the most high-risk records?
select country,count(Risk) As High_risk
from covid_19_cleaned
group by country
order by count(Risk) Desc
limit 1;

-- Q.9 Find the countries where deaths are greater than the average deaths.
select *
from  covid_19_cleaned
where  Deaths > (select  avg(Deaths) from covid_19_cleaned);

-- Q.10. Find the countries where recovered cases are greater than active cases.
select country,
sum(Recovered) As recovered_cases,
sum(Active)  as active_cases
from covid_19_cleaned 
group by country 
having sum(Recovered) > sum(Active); 
