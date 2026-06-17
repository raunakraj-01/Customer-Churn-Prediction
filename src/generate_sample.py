import pandas as pd
import numpy as np
import os

# Set random seed for reproducibility
np.random.seed(42)

def generate_churn_data(n_samples=5000):
    """Generates a synthetic customer churn dataset."""
    
    # Generate basic demographics
    customer_ids = [f"CUST_{i:05d}" for i in range(1, n_samples + 1)]
    genders = np.random.choice(["Male", "Female"], n_samples)
    ages = np.random.randint(18, 80, n_samples)
    senior_citizen = (ages >= 65).astype(int)
    
    # Generate account information
    tenure = np.random.randint(1, 72, n_samples) # months
    contract_types = np.random.choice(
        ["Month-to-month", "One year", "Two year"], 
        n_samples, 
        p=[0.55, 0.25, 0.20]
    )
    
    # Paperless billing
    paperless_billing = np.random.choice(["Yes", "No"], n_samples, p=[0.6, 0.4])
    
    # Services
    internet_service = np.random.choice(["DSL", "Fiber optic", "No"], n_samples, p=[0.35, 0.45, 0.20])
    tech_support = np.where(internet_service == "No", "No internet service", 
                            np.random.choice(["Yes", "No"], n_samples, p=[0.3, 0.7]))
    
    # Support tickets
    support_tickets = np.random.poisson(lam=1.5, size=n_samples)
    
    # Financials
    # Base monthly charge depends on services
    base_charge = np.where(internet_service == "Fiber optic", 70, 
                  np.where(internet_service == "DSL", 40, 20))
    monthly_charges = base_charge + np.random.normal(10, 5, n_samples)
    monthly_charges = np.round(np.clip(monthly_charges, 18, 120), 2)
    
    # Total charges roughly tenure * monthly
    total_charges = monthly_charges * tenure + np.random.normal(0, 50, n_samples)
    total_charges = np.round(np.clip(total_charges, 0, None), 2)
    
    # Calculate Churn Probability based on features (to make it realistic)
    churn_prob = 0.1 # base prob
    
    # Higher chance if Month-to-month
    churn_prob += np.where(contract_types == "Month-to-month", 0.25, -0.15)
    
    # Higher chance if short tenure
    churn_prob += np.where(tenure < 12, 0.15, -0.1)
    
    # Higher chance if high support tickets
    churn_prob += np.where(support_tickets > 2, 0.2, 0.0)
    
    # Lower chance if they have tech support
    churn_prob += np.where(tech_support == "Yes", -0.1, 0.05)
    
    # Fiber optic users tend to have higher churn in this mock scenario
    churn_prob += np.where(internet_service == "Fiber optic", 0.1, 0.0)
    
    # Clip probabilities between 0.05 and 0.95
    churn_prob = np.clip(churn_prob, 0.05, 0.95)
    
    # Generate actual churn labels
    churn_numeric = np.random.binomial(1, churn_prob)
    churn = np.where(churn_numeric == 1, "Yes", "No")
    
    # Create DataFrame
    df = pd.DataFrame({
        "CustomerID": customer_ids,
        "Gender": genders,
        "Age": ages,
        "SeniorCitizen": senior_citizen,
        "TenureMonths": tenure,
        "Contract": contract_types,
        "PaperlessBilling": paperless_billing,
        "InternetService": internet_service,
        "TechSupport": tech_support,
        "SupportTickets": support_tickets,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn
    })
    
    return df

if __name__ == "__main__":
    print("Generating synthetic churn data...")
    df = generate_churn_data(n_samples=5000)
    
    # Ensure output directory exists
    os.makedirs("data/raw", exist_ok=True)
    
    output_path = "data/raw/synthetic_churn_data.csv"
    df.to_csv(output_path, index=False)
    
    print(f"✅ Successfully generated {len(df)} records.")
    print(f"📊 Dataset saved to: {output_path}")
    print(f"⚠️ Churn Rate in dataset: {(df['Churn'] == 'Yes').mean() * 100:.1f}%")
